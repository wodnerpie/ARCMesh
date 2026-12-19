// W58 bounded runner (evaluation only, isolated native C++20, successor to W57).
//
// Modes:
//   w58_runner worker --name <label>
//       (--field <tsdf> --expect-field-sha256 <hex> | --synthetic <t1|t2|t3|d1|d2|d3|s2>)
//       --min-weight <f> --orient <0|1> --out <dest.ply> --report <json>
//       --cap-stage <none|whole|extract|orient|serialize> --cap-bytes <N> --delta-bytes <N>
//       [--parent-job 1] [--warmup-bytes N] [--warmup-combine 0|1] [--fault-inject 1]
//     Runs load -> extract -> validate -> orient -> serialize and writes
//     a JSON report. Main-thread stack is precommitted before any Job
//     limit (see w58_bounded.hpp). Stage policies extract/orient/serialize
//     use a worker-owned self-assigned Job Object adjusted only at stage
//     boundaries; the whole policy is owned by the launcher (below) and
//     held unchanged through write and exit. Direct worker invocation
//     with --cap-stage whole and no --parent-job falls back to a
//     worker-owned whole cap. No path raises a cap to write output or
//     the report: stage preflight (rigorous demand lower bound + 2MiB
//     reserve vs stage limit) refuses before payload allocations.
//     Exit 0 success, 10 graceful refusal/failure, 11 hardware fault
//     (distinct, never a refusal), 2 usage. The destination is only ever
//     written by the atomic move on success; refusals leave a
//     pre-existing destination byte-identical.
//   w58_runner launch <same worker args except the leading "worker">
//     Parent launcher: spawns the worker (suspended + assigned to a
//     launcher-owned Job Object for the whole policy, limit set before
//     resume), polls Job accounting while waiting (actual live member
//     count), waits (180 s timeout), reads the child's
//     PROCESS_MEMORY_COUNTERS_EX peaks, verifies reaping/PID exit and
//     zero live job members after wait. Writes --launch-report <json>.
//     Exit code passes through the worker's (0/10/11), 9 on timeout,
//     3 on launch/job setup or (worker-success) telemetry failure.
//
// Input-hash discipline: in --field mode the worker reads the file
// bytes ONCE, verifies SHA-256 against --expect-field-sha256 BEFORE
// parsing/use, and decodes the already-read bytes (replica AMTS v1
// reader, checksum-verified, after W52/W53). A mismatch refuses with
// W58_FAIL_INPUT_HASH and the field is never extracted from.
#include "w58_bounded.hpp"
#include "w58_sha256.hpp"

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
// Prospective t1-t3 are disjoint from every W57/W58-diagnostic field
// (W57 s1-s4 centre (-0.31,0.17,0.12) r0.66; diagnostic small sphere
// (0.11,-0.07,0.03) r0.62). Dev d1-d3 are disjoint from t1-t3 and are
// used only by the evaluator's pre-freeze dev mode. s2 is retained
// solely for W57-diagnosis regression comparisons.

struct SynthSpec { arcmesh::Vec3 centre; double radius; double voxel; int n; };

SynthSpec syntheticSpec(const std::string& name)
{
    if (name == "t1") return SynthSpec{{0.23, -0.41, 0.19}, 0.55, 0.052, 52};
    if (name == "t2") return SynthSpec{{-0.18, 0.29, -0.33}, 0.72, 0.038, 72};
    if (name == "t3") return SynthSpec{{0.41, 0.07, -0.21}, 0.62, 0.027, 96};
    if (name == "d1") return SynthSpec{{-0.05, 0.33, 0.27}, 0.58, 0.049, 54};
    if (name == "d2") return SynthSpec{{0.37, -0.19, -0.11}, 0.69, 0.041, 66};
    if (name == "d3") return SynthSpec{{0.12, 0.12, -0.44}, 0.64, 0.030, 88};
    if (name == "s2") return SynthSpec{{-0.31, 0.17, 0.12}, 0.66, 0.045, 60};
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
    return arcmesh::sampleField(arcmesh::sphereField({0.11, -0.07, 0.03}, 0.62),
                                arcmesh::centeredWindow({0.11, -0.07, 0.03}, 48, 0.05), so);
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
            w58::mulSatU64(blockSize, blockSize, vox);
            vox = vox > satMax / blockSize && blockSize != 0 ? satMax : vox * blockSize;
            perBlock = w58::addSatU64(sizeof(arcmesh::FusionBlock), 0);
            std::uint64_t voxBytes = 0;
            w58::mulSatU64(vox, sizeof(arcmesh::FusionVoxel), voxBytes);
            perBlock = w58::addSatU64(perBlock, voxBytes);
            w58::mulSatU64(blockCount, perBlock, decoded);
            lb = w58::addSatU64(fileSize, decoded);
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
                if (!w58::mulSatU64(blocks, span, nb)) return satMax;
                blocks = nb;
            }
            std::uint64_t perBlock = w58::addSatU64(
                sizeof(arcmesh::FusionBlock),
                static_cast<std::uint64_t>(kBlock * kBlock * kBlock) * sizeof(arcmesh::FusionVoxel));
            std::uint64_t total = 0;
            w58::mulSatU64(blocks, perBlock, total);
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
// distinct W58_FAIL_HARDWARE_FAULT with fault coordinates and exit 11;
// it never converts a fault into a cap refusal (the W57 mapping that
// hid 0xC00000FD). C++ bad_alloc escaping the composition maps by
// cappedInStage; every other outcome follows w58::classifyShieldCode.
// Stack precommit + stage preflight make faults on real paths
// exceptional (a gate failure if one occurs prospectively). Shield
// functions hold pointers only (MSVC C2712).

struct ShieldedCombine {
    const arcmesh::FusionResult* field = nullptr;
    const w56::Options* options = nullptr;
    w58::JobCap* job = nullptr;
    w58::MemorySampler* sampler = nullptr;
    w58::Telemetry* telem = nullptr;
    const w58::Hooks* hooks = nullptr;
    w58::StageControl* control = nullptr;
    w58::BoundedResult* out = nullptr;
    int status = 0; // 0 ok, 1 bad_alloc, 2 exception, 3 unknown, 4 SEH
    unsigned long seh = 0;
    w58::SehCapture cap;
    char what[192] = {};
};

__declspec(noinline) void combineShieldedBody(ShieldedCombine* a)
{
    try {
        *a->out = w58::combineBounded(*a->field, *a->options, a->job, a->sampler, *a->telem,
                                      *a->hooks, a->control);
        a->status = 0;
    } catch (const std::bad_alloc& e) {
        a->status = 1;
        w58::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (const std::exception& e) {
        a->status = 2;
        w58::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (...) {
        a->status = 3;
        w58::storeExceptionWhat(a->what, sizeof(a->what), "unknown exception");
    }
}

__declspec(noinline) void combineShielded(ShieldedCombine* a)
{
    __try {
        combineShieldedBody(a);
    } __except (w58::sehCaptureFilter(GetExceptionInformation(), &a->cap)) {
        a->status = 4;
        a->seh = a->cap.code;
    }
}

// Deliberate fault injection (evaluation regression for the hardware
// classification seam; --fault-inject 1 only).
struct ShieldedFault {
    int status = 0;
    w58::SehCapture cap;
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
    } __except (w58::sehCaptureFilter(GetExceptionInformation(), &a->cap)) {
        a->status = 4;
    }
}

struct ShieldedWrite {
    const std::filesystem::path* dest = nullptr;
    const arcmesh::Mesh* mesh = nullptr;
    w58::MemorySampler* sampler = nullptr;
    bool capped = false;
    w58::WriteResult* out = nullptr;
    int status = 0;
    unsigned long seh = 0;
    w58::SehCapture cap;
    char what[192] = {};
};

__declspec(noinline) void writeShieldedBody(ShieldedWrite* a)
{
    try {
        *a->out = w58::writeMeshAtomicBounded(*a->dest, *a->mesh, a->sampler, a->capped);
        a->status = 0;
    } catch (const std::bad_alloc& e) {
        a->status = 1;
        w58::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (const std::exception& e) {
        a->status = 2;
        w58::storeExceptionWhat(a->what, sizeof(a->what), e.what());
    } catch (...) {
        a->status = 3;
        w58::storeExceptionWhat(a->what, sizeof(a->what), "unknown exception");
    }
}

__declspec(noinline) void writeShielded(ShieldedWrite* a)
{
    __try {
        writeShieldedBody(a);
    } __except (w58::sehCaptureFilter(GetExceptionInformation(), &a->cap)) {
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
    w58::BoundedResult bounded;
    w58::WriteResult write;
    bool writeAttempted = false;
    w58::Telemetry telem;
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
    double stageSeconds[static_cast<std::size_t>(w58::Stage::Count)] = {};
    bool jobError = false;
    std::string jobErrorMessage;
    bool capRaisedForReport = false; // W58: never raised for report/write
    bool stageTransitionRaised = false;
    bool hardwareFault = false;
    char pendingWhat[192] = {}; // formatted into message in finish()
    std::string jobOwner = "none"; // launcher|worker|none
    bool parentJob = false;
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

    w58::precommitStack(); // before any Job limit exists (W57 stack-overflow fix)
    out.telem.capPolicy = capStage;
    out.telem.capBytes = (capStage == "whole") ? capBytes : deltaBytes;
    out.telem.capActive = capStage != "none";
    out.inputKind = args.has("field") ? "tsdf" : "synthetic";
    out.parentJob = args.get("parent-job", "0") == "1";
    out.warmupBytes = args.getU64("warmup-bytes", 0);
    out.warmupCombine = args.get("warmup-combine", "0") == "1";
    out.faultInject = args.get("fault-inject", "0") == "1";
    const bool needsJobEarly = capStage != "none";
    out.jobOwner = out.parentJob ? "launcher" : (needsJobEarly ? "worker" : "none");

    w58::StageControl control;
    if (capStage == "whole") {
        for (int i = 0; i < 5; ++i) {
            control.active[static_cast<std::size_t>(i)] = true;
            control.limit[static_cast<std::size_t>(i)] = capBytes;
        }
    }

    w58::JobCap job;
    w58::MemorySampler sampler;
    sampler.start();
    sampler.setStage(w58::Stage::Load);
    out.telem.privateAtStageStart[static_cast<std::size_t>(w58::Stage::Load)] =
        w58::snapshotMemory().privateBytes;

    auto finish = [&](bool ok) -> int {
        // W58: the cap is NEVER raised here. Stage preflight leaves
        // kReserveBytes untouched for the formatting below, and the hard
        // cap (launcher-owned for whole, worker-owned otherwise) stays
        // in effect through report write and exit.
        out.capRaisedForReport = false;
        if (out.code.empty() && out.bounded.codeFixedSet) out.code = out.bounded.codeFixed;
        if (out.message.empty() && out.bounded.exceptionWhat[0] != '\0') {
            out.message = std::string(w58::effectiveCode(out.bounded)) + " during stage " + out.bounded.failedStage +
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
        w58::fillSamplerTelemetry(out.telem, &sampler);
        const auto snap = w58::snapshotMemory();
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
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                const std::uint64_t v = out.telem.limitInStage[i];
                if (v == w58::kNoLimit) os << "null"; else os << v;
            }
            os << "],\n";
            os << "  \"stagePeakPrivate\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.stagePeakPrivate[i];
            }
            os << "],\n";
            os << "  \"stagePeakWorkingSet\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.stagePeakWorkingSet[i];
            }
            os << "],\n";
            os << "  \"stageLowerBounds\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.lowerBoundInStage[i];
            }
            os << "],\n";
            os << "  \"stageBaselinesPrivate\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.privateAtStageStart[i];
            }
            os << "],\n";
            os << "  \"stagePeakProcessAtStart\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.peakAtStageStart[i];
            }
            os << "],\n";
            os << "  \"stagePeakProcessAtEnd\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
                if (i) os << ",";
                os << out.telem.peakAtStageEnd[i];
            }
            os << "],\n";
            u64("reserveBytes", w58::kReserveBytes);
            os << "  \"stageSeconds\": [";
            for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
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

    // Job setup. Whole+launcher: the launcher owns the Job (limit set
    // before resume); this worker only preflights against capBytes.
    // Whole direct-worker fallback: worker-owned, limit applied after
    // warmup, before load. Stage policies: worker-owned, no limit until
    // the capped stage boundary hook.
    const bool needsJob = capStage != "none";
    const bool workerOwnedJob = needsJob && !out.parentJob;
    if (workerOwnedJob) {
        std::string err;
        if (!job.init(err)) {
            out.code = w58::kFailJobUnavailable;
            out.message = err;
            out.failedStage = "load";
            out.jobError = true;
            out.jobErrorMessage = err;
            return finish(false);
        }
    }

    // Optional heap warmup (before load). Stage/none policies: uncapped.
    // Whole+launcher: under the launcher cap (evaluator uses generous
    // caps for warm-whole arms). Whole direct fallback: before limit.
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

    if (workerOwnedJob && capStage == "whole") {
        std::string err;
        if (!job.setLimit(capBytes, err)) {
            out.code = w58::kFailJobUnavailable;
            out.message = err;
            out.failedStage = "load";
            out.jobError = true;
            out.jobErrorMessage = err;
            return finish(false);
        }
    }

    // Load-stage preflight (whole policy only): refuse before reading /
    // generating the field if its simultaneous demand lower bound plus
    // reserve cannot fit under the absolute cap.
    out.telem.privateAtStageStart[static_cast<std::size_t>(w58::Stage::Load)] =
        w58::snapshotMemory().privateBytes;
    out.telem.peakAtStageStart[static_cast<std::size_t>(w58::Stage::Load)] =
        w58::snapshotMemory().peakPrivateBytes;
    out.telem.limitInStage[static_cast<std::size_t>(w58::Stage::Load)] =
        control.active[static_cast<std::size_t>(w58::Stage::Load)]
            ? control.limit[static_cast<std::size_t>(w58::Stage::Load)]
            : w58::kNoLimit;
    if (control.active[static_cast<std::size_t>(w58::Stage::Load)]) {
        out.loadLowerBound = loadLowerBoundBytes(args);
        out.telem.lowerBoundInStage[static_cast<std::size_t>(w58::Stage::Load)] = out.loadLowerBound;
        const std::uint64_t base = out.telem.privateAtStageStart[static_cast<std::size_t>(w58::Stage::Load)];
        if (w58::preflightRefuses(base, control.limit[static_cast<std::size_t>(w58::Stage::Load)],
                                  out.loadLowerBound, control.reserveBytes)) {
            out.code = w58::kFailCapLoad;
            out.memoryFailure = true;
            std::snprintf(out.bounded.refusalKind, sizeof(out.bounded.refusalKind), "preflight");
            out.failedStage = "load";
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "preflight refusal at stage load: baseline=%llu lowerBound=%llu reserve=%llu limit=%llu",
                          static_cast<unsigned long long>(base),
                          static_cast<unsigned long long>(out.loadLowerBound),
                          static_cast<unsigned long long>(control.reserveBytes),
                          static_cast<unsigned long long>(control.limit[static_cast<std::size_t>(w58::Stage::Load)]));
            w58::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), buf);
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
            out.fieldSha256 = w58::Sha256::hashBytesHex(bytes.data(), bytes.size());
            const std::string expected = args.get("expect-field-sha256");
            // Hash verified BEFORE any decode/extraction use of the field.
            if (expected.empty() || out.fieldSha256 != expected) {
                out.code = w58::kFailInputHash;
                out.message = "field SHA-256 mismatch (expected " + expected + ", got " +
                              out.fieldSha256 + "); refusing before decode";
                out.failedStage = "load";
                return finish(false);
            }
            field = decodeField(bytes);
        } else if (args.has("synthetic")) {
            field = syntheticField(args.get("synthetic"));
        } else {
            out.code = w58::kFailPhaseException;
            out.message = "neither --field nor --synthetic given";
            out.failedStage = "load";
            return finish(false);
        }
    } catch (const std::exception& e) {
        if (w58::isAllocationFailure(e)) {
            out.memoryFailure = true;
            std::snprintf(out.bounded.refusalKind, sizeof(out.bounded.refusalKind), "allocation");
            out.failedStage = "load";
            out.code = control.active[static_cast<std::size_t>(w58::Stage::Load)] ? w58::kFailCapLoad : w58::kFailBadAlloc;
            w58::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), e.what());
        } else {
            out.code = w58::kFailPhaseException;
            out.message = std::string("load failed: ") + e.what();
            out.failedStage = "load";
        }
        return finish(false);
    }
    out.stageSeconds[static_cast<std::size_t>(w58::Stage::Load)] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - load0).count();
    out.fieldBlocks = field.blocks.size();
    out.fieldVoxelSize = field.voxelSize;
    {
        const w58::MemSnapshot snapEnd = w58::snapshotMemory();
        out.privateAfterLoad = snapEnd.privateBytes;
        out.peakAtLoadEnd = snapEnd.peakPrivateBytes;
        out.telem.privateAtStageEnd[static_cast<std::size_t>(w58::Stage::Load)] = out.privateAfterLoad;
        out.telem.peakAtStageEnd[static_cast<std::size_t>(w58::Stage::Load)] = out.peakAtLoadEnd;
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
    w58::Hooks hooks;
    auto cappedInStage = [&](w58::Stage s) {
        return control.active[static_cast<std::size_t>(s)];
    };
    // Stage-boundary hooks set this stage's control limit (absolute) from
    // the stage-entry baseline snapshot taken by combineBounded, and --
    // for worker-owned jobs -- the OS Job limit. Transitions to the
    // generous limit happen only after a capped stage has completed
    // (extract policy at orient entry; serialize policy at orient entry).
    hooks.beforeStage = [&](w58::Stage s) {
        std::string err;
        const std::size_t i = static_cast<std::size_t>(s);
        if (capStage == "extract") {
            if (s == w58::Stage::Extract) {
                const std::uint64_t lim = out.telem.privateAtStageStart[i] + deltaBytes;
                control.active[i] = true;
                control.limit[i] = lim;
                control.active[static_cast<std::size_t>(w58::Stage::Validate)] = true;
                control.limit[static_cast<std::size_t>(w58::Stage::Validate)] = lim;
                if (job.active() && !job.setLimit(lim, err)) hookError = err;
            } else if (s == w58::Stage::Orient) {
                control.active[i] = true;
                control.limit[i] = w58::kGenerousLimitBytes;
                control.active[static_cast<std::size_t>(w58::Stage::Serialize)] = true;
                control.limit[static_cast<std::size_t>(w58::Stage::Serialize)] = w58::kGenerousLimitBytes;
                if (job.active() && job.setLimit(w58::kGenerousLimitBytes, err)) out.stageTransitionRaised = true;
                else if (job.active()) hookError = err;
            }
        } else if (capStage == "orient") {
            if (s == w58::Stage::Orient) {
                out.privateAtOrientStart = out.telem.privateAtStageStart[i];
                const std::uint64_t lim = out.privateAtOrientStart + deltaBytes;
                control.active[i] = true;
                control.limit[i] = lim;
                control.active[static_cast<std::size_t>(w58::Stage::Serialize)] = true;
                control.limit[static_cast<std::size_t>(w58::Stage::Serialize)] = lim;
                if (job.active() && !job.setLimit(lim, err)) hookError = err;
            }
        } else if (capStage == "serialize") {
            if (s == w58::Stage::Orient) {
                control.active[i] = true;
                control.limit[i] = w58::kGenerousLimitBytes;
                if (job.active() && job.setLimit(w58::kGenerousLimitBytes, err)) out.stageTransitionRaised = true;
                else if (job.active()) hookError = err;
            }
        }
        // whole: control pre-set for every stage; launcher (or fallback
        // setup above) already applied the OS limit. none: inactive.
    };

    w58::BoundedResult bounded;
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
            sampler.setStage(w58::Stage::Orient);
            ShieldedFault fs;
            faultShielded(&fs);
            shield.status = fs.status;
            shield.seh = fs.cap.code;
            shield.cap = fs.cap;
            w58::storeExceptionWhat(shield.what, sizeof(shield.what), "fault-inject");
        } else {
            combineShielded(&shield);
        }
        out.faultAddr = shield.cap.faultAddr;
        out.faultInfo0 = shield.cap.faultInfo0;
        out.rspAtFault = shield.cap.rspAtFault;
        out.faultRip = shield.cap.faultRip;
        if (shield.status != 0) {
            const w58::Stage cur = sampler.currentStage();
            bounded = w58::BoundedResult{};
            bounded.ok = false;
            bounded.failedStage = w58::stageName(cur);
            const char* cls = w58::classifyShieldCode(shield.status, cappedInStage(cur), cur);
            if (shield.status == w58::ShieldSeh) {
                bounded.hardwareFault = true;
                bounded.memoryFailure = false;
                std::snprintf(bounded.refusalKind, sizeof(bounded.refusalKind), "hardware");
                std::snprintf(bounded.codeFixed, sizeof(bounded.codeFixed), "%s", cls);
                bounded.codeFixedSet = true;
                bounded.sehCode = shield.seh;
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "hardware fault 0x%08lX at stage %s faultAddr=0x%llx rsp=0x%llx rip=0x%llx (contained for reporting; distinct failure, not a refusal)",
                              shield.seh, w58::stageName(cur),
                              static_cast<unsigned long long>(shield.cap.faultAddr),
                              static_cast<unsigned long long>(shield.cap.rspAtFault),
                              static_cast<unsigned long long>(shield.cap.faultRip));
                w58::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), buf);
            } else if (shield.status == w58::ShieldBadAlloc) {
                bounded.memoryFailure = true;
                std::snprintf(bounded.refusalKind, sizeof(bounded.refusalKind), "allocation");
                bounded.code = cls;
                w58::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), shield.what);
            } else {
                bounded.code = cls;
                std::snprintf(bounded.refusalKind, sizeof(bounded.refusalKind), "phase");
                w58::storeExceptionWhat(bounded.exceptionWhat, sizeof(bounded.exceptionWhat), shield.what);
            }
            bounded.mesh = arcmesh::Mesh{};
        }
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i)
        out.stageSeconds[i] = out.telem.stageSeconds[i];
    out.bounded = std::move(bounded);
    out.privateAfterExtract =
        out.telem.privateAtStageEnd[static_cast<std::size_t>(w58::Stage::Extract)];
    if (!hookError.empty()) {
        out.jobError = true;
        out.jobErrorMessage = hookError;
    }
    // Fill stage limits the combine never entered (e.g. serialize after
    // an orient refusal) from the control state in effect at exit.
    for (std::size_t i = 0; i < static_cast<std::size_t>(w58::Stage::Count); ++i) {
        if (out.telem.limitInStage[i] == w58::kNoLimit && control.active[i]) {
            out.telem.limitInStage[i] = control.limit[i];
        }
    }
    sampler.setStage(w58::Stage::Serialize);
    if (!out.bounded.ok) {
        out.code = w58::effectiveCode(out.bounded);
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
        const w58::MemSnapshot snapS = w58::snapshotMemory();
        out.privateAtSerializeStart = snapS.privateBytes;
        const std::size_t si = static_cast<std::size_t>(w58::Stage::Serialize);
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
        out.telem.limitInStage[si] = control.active[si] ? control.limit[si] : w58::kNoLimit;
        const std::uint64_t lbSer = w58::serializeLowerBoundBytes(
            out.bounded.mesh.vertices.size(), out.bounded.mesh.triangles.size());
        out.telem.lowerBoundInStage[si] = lbSer;
        if (control.active[si] &&
            w58::preflightRefuses(snapS.privateBytes, control.limit[si], lbSer, control.reserveBytes)) {
            out.writeAttempted = false;
            out.code = w58::kFailCapSerialize;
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
            w58::storeExceptionWhat(out.pendingWhat, sizeof(out.pendingWhat), buf);
            return finish(false);
        }
    }
    out.writeAttempted = true;
    const bool cappedSerialize = control.active[static_cast<std::size_t>(w58::Stage::Serialize)];
    w58::WriteResult wr;
    {
        ShieldedWrite shield;
        shield.dest = &dest;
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
            wr = w58::WriteResult{};
            wr.ok = false;
            const char* cls = w58::classifyShieldCode(shield.status, cappedSerialize, w58::Stage::Serialize);
            if (shield.status == w58::ShieldSeh) {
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
                w58::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), buf);
            } else if (shield.status == w58::ShieldBadAlloc) {
                wr.memoryFailure = true;
                wr.code = cls;
                std::snprintf(wr.refusalKind, sizeof(wr.refusalKind), "allocation");
                w58::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), shield.what);
            } else {
                wr.code = cls;
                w58::storeExceptionWhat(wr.exceptionWhat, sizeof(wr.exceptionWhat), shield.what);
            }
            wr.tempCreated = std::filesystem::exists(dest.string() + ".w58tmp");
            wr.tempPath = dest.string() + ".w58tmp";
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
        const w58::MemSnapshot snapE = w58::snapshotMemory();
        const std::size_t si = static_cast<std::size_t>(w58::Stage::Serialize);
        out.telem.privateAtStageEnd[si] = snapE.privateBytes;
        out.telem.peakAtStageEnd[si] = snapE.peakPrivateBytes;
    }
    out.code = out.bounded.code; // W58_OK / W58_OK_DISABLED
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
    // argv: w58_runner launch --name ... (worker args) --launch-report <json> [--timeout-seconds N]
    Args args = parseArgs(argc, argv, 2);
    const std::filesystem::path launchReport = args.get("launch-report");
    const std::string timeoutStr = args.get("timeout-seconds", "180");
    DWORD timeoutMs = 180000;
    try { timeoutMs = static_cast<DWORD>(std::stoull(timeoutStr) * 1000ull); } catch (...) {}

    // Whole policy: launcher-owned Job Object. The child is created
    // suspended, assigned, limited to capBytes, then resumed; the
    // launcher holds the Job through write and exit and queries the
    // actual live member count from the parent side.
    const bool parentOwnedJob = args.get("cap-stage", "none") == "whole" && args.getU64("cap-bytes", 0) > 0;
    HANDLE hJob = nullptr;
    std::string jobSetupError;
    if (parentOwnedJob) {
        hJob = ::CreateJobObjectW(nullptr, nullptr);
        if (hJob == nullptr) jobSetupError = "CreateJobObjectW gle=" + std::to_string(::GetLastError());
    }

    // Rebuild the worker command line from the original argv (verbatim
    // tokens after "launch", excluding --launch-report/--timeout-seconds).
    std::string cmd = quoteArg(argv[0]) + " worker";
    if (parentOwnedJob) cmd += " --parent-job 1";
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
                                    CREATE_NO_WINDOW | (parentOwnedJob ? CREATE_SUSPENDED : 0),
                                    nullptr, nullptr, &si, &pi);
    if (!created) {
        std::ofstream os(launchReport);
        os << "{\n  \"launched\": false,\n  \"gle\": " << ::GetLastError() << "\n}\n";
        std::cerr << "CreateProcessW failed gle=" << ::GetLastError() << "\n";
        if (hJob) ::CloseHandle(hJob);
        return 3;
    }

    std::uint64_t jobActiveMaxDuring = 0;
    if (parentOwnedJob && jobSetupError.empty()) {
        if (!::AssignProcessToJobObject(hJob, pi.hProcess)) {
            jobSetupError = "AssignProcessToJobObject gle=" + std::to_string(::GetLastError());
        } else {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
            info.BasicLimitInformation.LimitFlags =
                JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_MEMORY;
            const std::uint64_t capB = args.getU64("cap-bytes", 0);
            info.ProcessMemoryLimit = static_cast<SIZE_T>(capB);
            info.JobMemoryLimit = static_cast<SIZE_T>(capB);
            if (!::SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &info, sizeof(info))) {
                jobSetupError = "SetInformationJobObject gle=" + std::to_string(::GetLastError());
            }
        }
    }
    if (parentOwnedJob) {
        if (!jobSetupError.empty()) {
            ::TerminateProcess(pi.hProcess, 9);
            ::WaitForSingleObject(pi.hProcess, 10000);
            DWORD ec = 0;
            ::GetExitCodeProcess(pi.hProcess, &ec);
            const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            {
                std::ofstream os(launchReport);
                os << "{\n  \"launched\": true,\n  \"jobSetupFailed\": true,\n";
                os << "  \"jobError\": \"" << jsonEscape(jobSetupError) << "\",\n";
                os << "  \"workerExitCode\": " << ec << ",\n";
                os << "  \"workerPid\": " << pi.dwProcessId << ",\n";
                os << "  \"timedOut\": false,\n  \"wallSeconds\": " << fmtNum(wall) << "\n}\n";
            }
            ::CloseHandle(pi.hThread);
            ::CloseHandle(pi.hProcess);
            if (hJob) ::CloseHandle(hJob);
            std::cerr << "LAUNCH job setup failed: " << jobSetupError << "\n";
            return 3;
        }
        ::ResumeThread(pi.hThread);
    }

    bool timedOut = false;
    {
        DWORD waitedMs = 0;
        for (;;) {
            const DWORD wr = ::WaitForSingleObject(pi.hProcess, 5);
            if (wr == WAIT_OBJECT_0) break;
            if (wr == WAIT_TIMEOUT) {
                waitedMs += 5;
                if (parentOwnedJob && hJob) {
                    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc{};
                    if (::QueryInformationJobObject(hJob, JobObjectBasicAccountingInformation, &acc, sizeof(acc), nullptr)) {
                        if (acc.ActiveProcesses > jobActiveMaxDuring) jobActiveMaxDuring = acc.ActiveProcesses;
                    }
                }
                if (waitedMs >= timeoutMs) {
                    timedOut = true;
                    ::TerminateProcess(pi.hProcess, 9);
                    ::WaitForSingleObject(pi.hProcess, 10000);
                    break;
                }
                continue;
            }
            break; // WAIT_FAILED: fall through to exit-code capture
        }
    }
    std::uint64_t jobActiveAfterWait = 0, jobTotalProcesses = 0;
    // AfterWait accounting is queried after the process/thread handles
    // are closed below (a terminated process remains a job member until
    // its last handle closes).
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
    if (parentOwnedJob && hJob) {
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acc{};
        if (::QueryInformationJobObject(hJob, JobObjectBasicAccountingInformation, &acc, sizeof(acc), nullptr)) {
            jobActiveAfterWait = acc.ActiveProcesses;
            jobTotalProcesses = acc.TotalProcesses;
        } else {
            jobActiveAfterWait = 999999; // query failure must be visible, not silent zero
        }
    }
    if (hJob) ::CloseHandle(hJob);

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
        os << "  \"jobOwner\": \"" << (parentOwnedJob ? "launcher" : (args.get("cap-stage", "none") != "none" ? "worker" : "none")) << "\",\n";
        os << "  \"jobActiveProcessesMaxDuring\": " << jobActiveMaxDuring << ",\n";
        os << "  \"jobActiveProcessesAfterWait\": " << jobActiveAfterWait << ",\n";
        os << "  \"jobTotalProcesses\": " << jobTotalProcesses << ",\n";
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
    if (!countersOk && exitCode == 0) return 3;
    return static_cast<int>(exitCode);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w58_runner <worker|launch> ...\n";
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
