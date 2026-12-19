// W60 isolated native CPU runner: publication-hardening launcher
// (evaluation only). Successor to W59 that reuses W59 components
// instead of forking the runner: the compute worker is the pristine
// W59 worker binary (--worker-exe, built read-only from
// tools/w59_runner.cpp into a W60 build directory by
// tools/w60_build_w59worker.bat and invoked ONLY in its "worker"
// mode under this launcher; the unsafe W59 launcher/`--stage-out`
// path is never invoked). W59 header helpers (Job accounting/PID
// queries, decidePublication, memory caps, fault classification,
// mesh parity semantics) are reused via w60_bounded.hpp ->
// w59_bounded.hpp.
//
// Modes:
//   w60_runner genfield --synthetic <d1|d2|d3|v1|v2|v3> --gen-out <path>
//     Generates a fresh synthetic sphere field (disjoint from every
//     W59 u/e field), encoded as AMTS v1 for the W59 worker's
//     --field mode, written CREATE_NEW (refuses an existing path).
//     Prints the file SHA-256. Development fields are d1-d3;
//     prospective fields are v1-v3 (see w60_bounded.hpp header).
//   w60_runner launch --name <label> --field <amts> [--min-weight f]
//       --orient <0|1> --out <final.ply> --report <worker-report.json>
//       --launch-report <launch.json> --worker-exe <w59_worker.exe>
//       --cap-stage <none|whole|extract|orient|serialize>
//       --cap-bytes <N> --delta-bytes <N> [worker controls as in W59]
//       [--timeout-seconds f] [--inject-query-failure 1]
//       [--inject-publish-failure 1] [--inject-unexpected-output 1]
//       [--hold-before-publish-ms N]        (last four: controls only)
//     Launcher-owned Job on EVERY path (none uses a generous 8 GiB
//     tracking limit), DETACHED_PROCESS worker, affirmative-zero
//     drain while the Job handle is open — then, and only then,
//     verified publication. Staging is a fresh exclusive per-attempt
//     directory "<finalParent>/.w60attempt-<leaf>-..." created by
//     this launcher; the worker writes only
//     "<attempt>/staged.ply" inside it. No caller-supplied staging
//     path exists (--stage-out is rejected). No file is overwritten
//     or deleted: the destination and both report paths must be
//     absent, stale siblings (<final>.w59stage/.w59tmp/.w60stage/
//     .w60tmp) refuse, publication is MoveFileExW WITHOUT
//     REPLACE_EXISTING with staged->published identity/size/hash
//     re-verification, and the worker report is copied out with
//     CREATE_NEW before publication. Every outcome writes an
//     exclusive manifest.json inside the attempt directory (status,
//     staged hash/identity, zero-proof state) and an exclusive
//     launch report; failures preserve the staged artifact in the
//     attempt directory, outside the published namespace.
//     Exit: 0 published; worker 10/11 passthrough on a clean worker
//     failure; 9 timeout; 3 any setup/preflight/zero-proof/
//     publication failure.
//   w60_runner sleeper <ms>   (control child, as in W59)
//
// Memory ceiling, SEH fault classification (worker exit 11 =
// W59_FAIL_HARDWARE_FAULT, never a cap refusal) and mesh byte parity
// are the W59 worker's, unchanged.
#include "w60_bounded.hpp"

#include "geometry/analytic_field.h"

#include <algorithm>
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

std::string strListJson(const std::vector<std::string>& items)
{
    std::string s = "[";
    for (std::size_t i = 0; i < items.size(); ++i) {
        if (i) s += ",";
        s += "\"" + jsonEscape(items[i]) + "\"";
    }
    s += "]";
    return s;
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

std::filesystem::path absNorm(const std::string& s)
{
    std::error_code ec;
    std::filesystem::path p = std::filesystem::absolute(std::filesystem::path(s), ec);
    return p.lexically_normal();
}

// ---- genfield: fresh synthetic AMTS v1 fields --------------------------------
// Specs are disjoint (centre/radius/voxel/window) from every W59
// u1-u3/e1-e3 field and from each other. Encoding matches the W59
// worker replica reader exactly (AMTS, version 1, FNV-1a over the
// block payload appended as u64).

std::uint64_t fnv1a(const std::uint8_t* data, std::size_t size)
{
    std::uint64_t hash = 14695981039346656037ull;
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= data[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

struct SynthSpec { arcmesh::Vec3 centre; double radius; double voxel; int n; };

bool syntheticSpec(const std::string& name, SynthSpec& out)
{
    if (name == "d1") { out = {{-0.37, -0.29, 0.19}, 0.55, 0.050, 56}; return true; }
    if (name == "d2") { out = {{0.31, 0.27, -0.31}, 0.69, 0.042, 66}; return true; }
    if (name == "d3") { out = {{-0.07, -0.41, 0.29}, 0.62, 0.035, 82}; return true; }
    if (name == "v1") { out = {{0.23, -0.19, 0.37}, 0.58, 0.046, 60}; return true; }
    if (name == "v2") { out = {{-0.29, 0.39, -0.11}, 0.72, 0.038, 72}; return true; }
    if (name == "v3") { out = {{0.13, 0.17, -0.43}, 0.64, 0.030, 96}; return true; }
    return false;
}

template <class T>
void appendPod(std::vector<std::uint8_t>& bytes, const T& value)
{
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

int runGenfield(const Args& args)
{
    SynthSpec spec{};
    const std::string name = args.get("synthetic");
    if (!syntheticSpec(name, spec)) {
        std::cerr << "genfield: unknown synthetic field '" << name
                  << "' (expected d1|d2|d3|v1|v2|v3)\n";
        return 2;
    }
    const std::filesystem::path outPath = args.get("gen-out");
    if (outPath.empty()) {
        std::cerr << "genfield: --gen-out required\n";
        return 2;
    }
    if (w60::existsAny(outPath)) {
        std::cerr << "genfield: refusing existing path " << outPath.string() << "\n";
        return 3;
    }
    arcmesh::SampleOptions so;
    so.voxelSize = spec.voxel;
    arcmesh::FusionResult field = arcmesh::sampleField(
        arcmesh::sphereField(spec.centre, spec.radius),
        arcmesh::centeredWindow(spec.centre, static_cast<std::uint32_t>(spec.n), spec.voxel), so);
    for (auto& block : field.blocks)
        for (auto& voxel : block.voxels)
            if (voxel.weight > 0.0f) voxel.weight *= 2.0f; // as W59 synthetic fields

    std::vector<std::uint8_t> bytes;
    const char magic[4] = {'A', 'M', 'T', 'S'};
    bytes.insert(bytes.end(), magic, magic + 4);
    appendPod<std::uint32_t>(bytes, 1u);
    appendPod<double>(bytes, field.voxelSize);
    appendPod<std::uint32_t>(bytes, field.blockSize);
    appendPod<double>(bytes, field.truncation);
    appendPod<std::uint64_t>(bytes, static_cast<std::uint64_t>(field.blocks.size()));
    const std::size_t payloadBegin = bytes.size(); // 36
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
    const std::uint64_t checksum = fnv1a(bytes.data() + payloadBegin, bytes.size() - payloadBegin);
    appendPod<std::uint64_t>(bytes, checksum);

    std::string error;
    if (!w60::writeBytesExclusive(outPath, bytes.data(), bytes.size(), error)) {
        std::cerr << "genfield: " << error << "\n";
        return 3;
    }
    const std::string sha = w59::Sha256::hashBytesHex(bytes.data(), bytes.size());
    std::cout << "GENFIELD name=" << name << " sha256=" << sha
              << " size=" << bytes.size() << " blocks=" << field.blocks.size() << "\n";
    return 0;
}

// ---- Launcher ------------------------------------------------------------------

bool dupInheritable(HANDLE src, HANDLE& out)
{
    out = nullptr;
    return ::DuplicateHandle(::GetCurrentProcess(), src, ::GetCurrentProcess(), &out,
                             0, TRUE, DUPLICATE_SAME_ACCESS) != FALSE;
}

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
    Args args = parseArgs(argc, argv, 2);
    const std::string name = args.get("name", "unnamed");
    const std::string capStage = args.get("cap-stage", "none");
    const std::uint64_t capBytes = args.getU64("cap-bytes", 0);
    const bool injectQueryFailure = args.get("inject-query-failure", "0") == "1";
    const bool injectPublishFailure = args.get("inject-publish-failure", "0") == "1";
    const bool injectUnexpected = args.get("inject-unexpected-output", "0") == "1";
    const std::uint64_t holdBeforePublishMs = args.getU64("hold-before-publish-ms", 0);
    double timeoutSeconds = 180.0;
    {
        const double v = std::atof(args.get("timeout-seconds", "180").c_str());
        if (v > 0.0) timeoutSeconds = v;
    }
    const DWORD timeoutMs = static_cast<DWORD>(timeoutSeconds * 1000.0);
    const unsigned long launcherPid = ::GetCurrentProcessId();

    if (args.get("out").empty() || args.get("report").empty() ||
        args.get("launch-report").empty() || args.get("worker-exe").empty() ||
        args.get("field").empty()) {
        std::cerr << "LAUNCH usage: --out --report --launch-report --worker-exe --field "
                     "are all required (no --stage-out, no --synthetic)\n";
        return 2;
    }
    const std::filesystem::path finalAbs = absNorm(args.get("out"));
    const std::filesystem::path reportExt = absNorm(args.get("report"));
    const std::filesystem::path launchReport = absNorm(args.get("launch-report"));
    const std::filesystem::path workerExe = absNorm(args.get("worker-exe"));
    const std::filesystem::path fieldAbs = absNorm(args.get("field"));
    const std::filesystem::path finalParent = finalAbs.parent_path();

    const auto wall0 = std::chrono::steady_clock::now();

    // --- Outcome state (recorded into manifest + launch report) ---
    std::string status = "UNSET";
    std::string reason;
    std::filesystem::path attemptDir;
    std::filesystem::path stagedPath;
    std::filesystem::path attemptWorkerReport;
    std::string fieldSha;
    std::uint64_t fieldSize = 0;
    w60::FileId fieldId;
    unsigned long workerPid = 0;
    DWORD workerExit = 0;
    bool timedOut = false;
    bool setupFailed = false;
    bool countersOkFlag = false;
    bool jobQueryPerformed = false;
    std::uint64_t parentPeakPrivate = 0, parentPeakWs = 0, parentPrivate = 0;
    std::uint64_t jobActiveMaxDuring = 0;
    std::vector<unsigned long> observedDuringPids;
    std::vector<unsigned long> outlivedPids;
    std::vector<unsigned long> terminatedOwned;
    JobSnap initialSnap, finalSnap;
    bool jobZeroVerifiedFinal = false;
    bool jobFinalRealZero = false;
    bool jobCleanExitVerified = false;
    bool jobQueryOkFinal = false;
    bool jobFinalRealQueryOk = false;
    bool jobDrainTimedOut = false;
    unsigned long jobDrainMs = 0;
    unsigned long injectedGle = 0;
    bool stagedVerified = false;
    bool contentsExact = false;
    bool unexpectedOutput = false;
    bool destinationAbsentAtDecision = false;
    std::string stagedSha;
    std::uint64_t stagedSize = 0;
    w60::FileId stagedId;
    bool published = false;
    std::string publishedSha;
    w60::FileId publishedId;
    unsigned long publishGle = 0;
    std::string publishError;
    bool reportCopied = false;
    std::vector<std::string> attemptEntries;
    std::string workerCmd;
    std::string extraDetail;

    auto finish = [&](const std::string& st, const std::string& rs, int exitCode) -> int {
        status = st;
        reason = rs;
        const double wall =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
        // End-state facts (read-only; nothing is ever removed).
        const bool finalExistsEnd = w60::existsAny(finalAbs);
        std::string finalShaEnd;
        w60::FileId finalIdEnd;
        if (finalExistsEnd && w60::isRegularFilePath(finalAbs)) {
            std::uint64_t sz = 0;
            w60::hashPath(finalAbs, finalShaEnd, sz, finalIdEnd);
        }
        const bool stagedExistsEnd = w60::existsAny(stagedPath);

        auto commonFields = [&](const char* schema) {
            std::string s;
            auto u64 = [&](const char* k, std::uint64_t v) {
                s += std::string("  \"") + k + "\": " + std::to_string(v) + ",\n";
            };
            auto boolean = [&](const char* k, bool v) {
                s += std::string("  \"") + k + "\": " + (v ? "true" : "false") + ",\n";
            };
            s += std::string("{\n  \"schema\": \"") + schema + "\",\n";
            s += "  \"status\": \"" + jsonEscape(status) + "\",\n";
            s += "  \"reason\": \"" + jsonEscape(reason) + "\",\n";
            s += "  \"name\": \"" + jsonEscape(name) + "\",\n";
            boolean("callerStageOutSupplied", args.has("stage-out"));
            s += "  \"finalPath\": \"" + jsonEscape(finalAbs.string()) + "\",\n";
            s += "  \"attemptDir\": \"" + jsonEscape(attemptDir.string()) + "\",\n";
            s += "  \"stagedPath\": \"" + jsonEscape(stagedPath.string()) + "\",\n";
            boolean("stagedExistsAtEnd", stagedExistsEnd);
            u64("stagedSizeBytes", stagedSize);
            s += "  \"stagedSha256\": \"" + jsonEscape(stagedSha) + "\",\n";
            s += "  \"stagedFileId\": \"" + stagedId.str() + "\",\n";
            boolean("stagedVerified", stagedVerified);
            boolean("attemptContentsExact", contentsExact);
            boolean("unexpectedOutput", unexpectedOutput);
            s += "  \"attemptEntriesAtDecision\": " + strListJson(attemptEntries) + ",\n";
            boolean("destinationAbsentAtDecision", destinationAbsentAtDecision);
            s += "  \"fieldPath\": \"" + jsonEscape(fieldAbs.string()) + "\",\n";
            s += "  \"fieldSha256\": \"" + jsonEscape(fieldSha) + "\",\n";
            u64("fieldSizeBytes", fieldSize);
            s += "  \"fieldFileId\": \"" + fieldId.str() + "\",\n";
            s += "  \"workerExe\": \"" + jsonEscape(workerExe.string()) + "\",\n";
            u64("workerPid", workerPid);
            u64("workerExitCode", workerExit);
            boolean("timedOut", timedOut);
            boolean("setupFailed", setupFailed);
            boolean("countersOk", countersOkFlag);
            u64("parentPeakPrivateBytes", parentPeakPrivate);
            u64("parentPeakWorkingSetBytes", parentPeakWs);
            u64("parentPrivateBytesAtExit", parentPrivate);
            u64("jobActiveProcessesMaxDuring", jobActiveMaxDuring);
            s += "  \"jobObservedDuringPids\": " + pidListJson(observedDuringPids) + ",\n";
            u64("jobActiveInitial", initialSnap.active);
            s += "  \"jobPidsInitial\": " + pidListJson(initialSnap.pids) + ",\n";
            u64("jobActiveFinal", finalSnap.active);
            u64("jobAssignedFinal", finalSnap.assigned);
            s += "  \"jobPidsFinal\": " + pidListJson(finalSnap.pids) + ",\n";
            boolean("jobZeroVerifiedFinal", jobZeroVerifiedFinal);
            boolean("jobFinalRealZeroAfterCleanup", jobFinalRealZero);
            boolean("jobCleanExitVerified", jobCleanExitVerified);
            boolean("jobQueryOkFinal", jobQueryOkFinal);
            boolean("jobFinalRealQueryOk", jobFinalRealQueryOk);
            boolean("jobDrainTimedOut", jobDrainTimedOut);
            u64("jobDrainMs", jobDrainMs);
            boolean("jobQueryFailureInjected", injectQueryFailure);
            s += "  \"jobOwner\": \"launcher\",\n";
            boolean("jobVerificationApplicable", jobQueryPerformed);
            boolean("jobHandleOpenAtFinalQuery", jobQueryPerformed);
            u64("injectedQueryGle", injectedGle);
            s += "  \"outlivedPids\": " + pidListJson(outlivedPids) + ",\n";
            s += "  \"terminatedOwnedPids\": " + pidListJson(terminatedOwned) + ",\n";
            boolean("published", published);
            s += "  \"publishedSha256\": \"" + jsonEscape(publishedSha) + "\",\n";
            s += "  \"publishedFileId\": \"" + publishedId.str() + "\",\n";
            u64("publishGle", publishGle);
            s += "  \"publishError\": \"" + jsonEscape(publishError) + "\",\n";
            boolean("reportCopied", reportCopied);
            s += "  \"reportPath\": \"" + jsonEscape(reportExt.string()) + "\",\n";
            s += "  \"attemptWorkerReport\": \"" +
                 jsonEscape(attemptWorkerReport.string()) + "\",\n";
            boolean("finalExistsAtEnd", finalExistsEnd);
            s += "  \"finalSha256AtEnd\": \"" + jsonEscape(finalShaEnd) + "\",\n";
            s += "  \"finalFileIdAtEnd\": \"" + finalIdEnd.str() + "\",\n";
            s += "  \"detail\": \"" + jsonEscape(extraDetail) + "\",\n";
            s += "  \"wallSeconds\": " + fmtNum(wall) + ",\n";
            return s;
        };

        int finalExitCode = exitCode;
        if (!attemptDir.empty()) {
            const std::filesystem::path manifestPath = attemptDir / "manifest.json";
            std::string manifest = commonFields("w60_attempt_manifest_v1");
            manifest += "  \"launchReportPath\": \"" + jsonEscape(launchReport.string()) + "\"\n}\n";
            std::string err;
            if (!w60::writeTextExclusive(manifestPath, manifest, err)) {
                std::cerr << "LAUNCH manifest write failed: " << err << "\n";
                finalExitCode = 3;
            }
            std::string launch = commonFields("w60_launch_report_v1");
            launch += "  \"attemptManifestPath\": \"" + jsonEscape(manifestPath.string()) +
                      "\",\n";
            launch += "  \"command\": \"" + jsonEscape(workerCmd) + "\"\n}\n";
            if (!w60::writeTextExclusive(launchReport, launch, err)) {
                std::cerr << "LAUNCH launch-report write failed: " << err << "\n";
                finalExitCode = 3;
            }
        }
        std::cout << "LAUNCH60 status=" << status << " workerExit=" << workerExit
                  << " timedOut=" << (timedOut ? 1 : 0) << " published=" << (published ? 1 : 0)
                  << " jobZeroFinal=" << (jobZeroVerifiedFinal ? 1 : 0)
                  << " jobClean=" << (jobCleanExitVerified ? 1 : 0)
                  << " attempt=" << attemptDir.string() << "\n";
        return finalExitCode;
    };

    // --- Fresh exclusive attempt directory (same parent => same volume) ---
    {
        std::string err;
        if (!w60::createFreshAttemptDir(finalParent, finalAbs.filename().string(),
                                        attemptDir, err)) {
            std::cerr << "LAUNCH60 attempt-dir creation failed: " << err << "\n";
            return 3; // cannot attribute evidence safely; nothing touched
        }
    }
    stagedPath = attemptDir / "staged.ply";
    attemptWorkerReport = attemptDir / "worker-report.json";

    // --- Preflight (fail closed; preservation is the rule) ---
    if (args.has("stage-out")) {
        return finish("CALLER_STAGE_OUT_REJECTED",
                      "W60 takes no caller-supplied staging path; refusing", 3);
    }
    if (args.has("synthetic")) {
        return finish("SYNTHETIC_REJECTED",
                      "W60 launch requires --field (fresh genfield AMTS input)", 3);
    }
    if (w60::existsAny(finalAbs)) {
        extraDetail = "destination already exists";
        return finish("DESTINATION_EXISTS", extraDetail, 3);
    }
    {
        std::string which;
        if (w60::staleSiblingExists(finalAbs, which)) {
            extraDetail = "stale sibling present: " + which;
            return finish("STALE_SIBLING", extraDetail, 3);
        }
    }
    if (w60::existsAny(reportExt)) {
        return finish("REPORT_EXISTS", "worker-report destination already exists", 3);
    }
    if (w60::existsAny(launchReport)) {
        return finish("LAUNCH_REPORT_EXISTS", "launch-report path already exists", 3);
    }
    {
        const std::pair<std::filesystem::path, std::filesystem::path> pairs[] = {
            {finalAbs, reportExt}, {finalAbs, launchReport}, {reportExt, launchReport},
            {finalAbs, fieldAbs}, {reportExt, fieldAbs}, {launchReport, fieldAbs},
            {finalAbs, stagedPath}, {reportExt, stagedPath}, {fieldAbs, stagedPath},
            {finalAbs, workerExe}, {reportExt, workerExe}};
        for (const auto& pr : pairs) {
            if (w60::pathsAlias(pr.first, pr.second)) {
                extraDetail = "alias: " + pr.first.string() + " == " + pr.second.string();
                return finish("ALIAS_REJECTED", extraDetail, 3);
            }
        }
        if (w60::pathIsInsideDir(finalAbs, attemptDir) ||
            w60::pathIsInsideDir(reportExt, attemptDir) ||
            w60::pathIsInsideDir(launchReport, attemptDir)) {
            return finish("ALIAS_REJECTED", "output path inside attempt directory", 3);
        }
    }
    if (!w60::isRegularFilePath(workerExe)) {
        return finish("WORKER_EXE_MISSING", "worker exe not a regular file: " +
                                                workerExe.string(), 3);
    }
    if (!w60::isRegularFilePath(fieldAbs)) {
        return finish("INPUT_MISSING", "field input not a regular file: " +
                                           fieldAbs.string(), 3);
    }
    if (!w60::hashPath(fieldAbs, fieldSha, fieldSize, fieldId) || !fieldId.valid) {
        return finish("INPUT_UNREADABLE", "cannot hash field input", 3);
    }
    {
        const std::uint64_t volFinal = w60::volumeSerialOfPath(finalAbs);
        unsigned long gle = 0;
        const w60::FileId volAttempt = w60::identityOfPath(attemptDir, gle);
        if (!volAttempt.valid || volFinal == 0 || volAttempt.volume != volFinal) {
            return finish("VOLUME_MISMATCH",
                          "staging volume differs from destination volume", 3);
        }
    }
    if (capStage == "whole" && capBytes == 0) {
        return finish("CAP_CONFIG_INVALID", "whole policy requires cap-bytes > 0", 3);
    }
    const std::uint64_t initialLimit =
        capStage == "whole" ? capBytes : w59::kGenerousLimitBytes;
    const DWORD kGraceMs = 2000;
    const DWORD kDrainMaxMs = 7000;

    // --- Launcher-owned Job (every path; none = generous tracking job) ---
    HANDLE hJob = nullptr;
    HANDLE hJobInh = nullptr;
    std::string jobSetupError;
    {
        hJob = ::CreateJobObjectW(nullptr, nullptr);
        if (hJob == nullptr) {
            jobSetupError = "CreateJobObjectW gle=" + std::to_string(::GetLastError());
        } else if (!dupInheritable(hJob, hJobInh)) {
            jobSetupError = "DuplicateHandle(job,inheritable) gle=" +
                            std::to_string(::GetLastError());
        }
    }
    if (!jobSetupError.empty()) {
        extraDetail = jobSetupError;
        if (hJob) ::CloseHandle(hJob);
        return finish("JOB_SETUP_FAILED", jobSetupError, 3);
    }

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
    auto observeSnap = [&](const JobSnap& s) {
        if (s.accOk && s.active > jobActiveMaxDuring) jobActiveMaxDuring = s.active;
        for (unsigned long pid : s.pids) {
            if (std::find(observedDuringPids.begin(), observedDuringPids.end(), pid) ==
                observedDuringPids.end())
                observedDuringPids.push_back(pid);
        }
    };
    std::function<bool(unsigned long)> terminateOwned = [&](unsigned long pid) -> bool {
        if (!w59::pidSafeForOwnedTermination(pid, launcherPid)) return false;
        if (std::find(terminatedOwned.begin(), terminatedOwned.end(), pid) !=
            terminatedOwned.end())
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

    // --- Worker command: pristine W59 worker, staged paths in attempt dir ---
    std::string cmd;
    {
        cmd = quoteArg(workerExe.string()) + " worker";
        for (int i = 2; i < argc; ++i) {
            const std::string tok = argv[i];
            if (tok == "--launch-report" || tok == "--timeout-seconds" ||
                tok == "--inject-query-failure" || tok == "--inject-publish-failure" ||
                tok == "--inject-unexpected-output" || tok == "--hold-before-publish-ms" ||
                tok == "--worker-exe" || tok == "--out" || tok == "--report" ||
                tok == "--stage-out" || tok == "--field" ||
                tok == "--expect-field-sha256" || tok == "--parent-job" ||
                tok == "--parent-job-handle" || tok == "--synthetic") {
                ++i;
                continue;
            }
            cmd += " " + quoteArg(tok);
        }
        cmd += " --field " + quoteArg(fieldAbs.string());
        cmd += " --expect-field-sha256 " + fieldSha;
        cmd += " --out " + quoteArg(stagedPath.string());
        cmd += " --report " + quoteArg(attemptWorkerReport.string());
        cmd += " --parent-job 1 --parent-job-handle " +
               std::to_string(static_cast<unsigned long long>(
                   reinterpret_cast<UINT_PTR>(hJobInh)));
        workerCmd = cmd;
    }

    // --- Inheritable std handles + suspended detached creation (as W59) ---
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
            stdChosen[i] = raw;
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
            jobSetupError = "proc-thread-attribute setup gle=" +
                            std::to_string(::GetLastError());
            attrList = nullptr;
        } else {
            createFlags |= EXTENDED_STARTUPINFO_PRESENT;
        }
    }
    PROCESS_INFORMATION pi{};
    BOOL created = FALSE;
    if (jobSetupError.empty()) {
        std::wstring cmdW(cmd.begin(), cmd.end()); // ASCII paths in this evaluation
        ::SetLastError(0);
        created = ::CreateProcessW(nullptr, cmdW.data(), nullptr, nullptr,
                                   inheritList.empty() ? FALSE : TRUE, createFlags,
                                   nullptr, nullptr,
                                   reinterpret_cast<STARTUPINFOW*>(&siex), &pi);
        if (!created)
            jobSetupError = "CreateProcessW gle=" + std::to_string(::GetLastError());
    }
    if (attrList != nullptr) ::DeleteProcThreadAttributeList(attrList);
    for (HANDLE h : handlesToCloseAfterCreate) ::CloseHandle(h);
    if (hJobInh != nullptr) { ::CloseHandle(hJobInh); hJobInh = nullptr; }
    if (!created) {
        extraDetail = jobSetupError;
        if (hJob) ::CloseHandle(hJob);
        return finish("WORKER_CREATE_FAILED", jobSetupError, 3);
    }
    workerPid = pi.dwProcessId;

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

    if (!jobSetupError.empty()) {
        setupFailed = true;
        ::TerminateProcess(pi.hProcess, 9);
        terminatedOwned.push_back(workerPid);
        ::WaitForSingleObject(pi.hProcess, 10000);
        ::GetExitCodeProcess(pi.hProcess, &workerExit);
        initialSnap = takeSnap();
        jobQueryPerformed = true;
        DrainOutcome d = drainToZero(200, kDrainMaxMs);
        finalSnap = d.finalSnap;
        jobFinalRealZero = d.finalZero;
        jobFinalRealQueryOk = d.queryOkFinal;
        jobDrainTimedOut = d.timedOut;
        jobDrainMs = d.elapsedMs;
        outlivedPids = d.outlivedPids;
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        ::CloseHandle(hJob);
        hJob = nullptr;
        extraDetail = jobSetupError;
        return finish("JOB_SETUP_FAILED", jobSetupError, 3);
    }
    ::ResumeThread(pi.hThread);

    // --- Wait (real elapsed) + observe ---
    {
        const DWORD waitStartTick = ::GetTickCount64();
        for (;;) {
            const DWORD wr = ::WaitForSingleObject(pi.hProcess, 5);
            if (wr == WAIT_OBJECT_0) break;
            if (wr == WAIT_TIMEOUT) {
                const DWORD waitedMs = ::GetTickCount64() - waitStartTick;
                observeSnap(takeSnap());
                if (waitedMs >= timeoutMs) {
                    timedOut = true;
                    ::TerminateProcess(pi.hProcess, 9);
                    terminatedOwned.push_back(workerPid);
                    ::WaitForSingleObject(pi.hProcess, 10000);
                    break;
                }
                continue;
            }
            break;
        }
    }
    ::GetExitCodeProcess(pi.hProcess, &workerExit);
    {
        PROCESS_MEMORY_COUNTERS_EX counters{};
        counters.cb = sizeof(counters);
        const BOOL ok = ::GetProcessMemoryInfo(
            pi.hProcess, reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
            sizeof(counters));
        countersOkFlag = ok != FALSE;
        if (countersOkFlag) {
            parentPeakPrivate = static_cast<std::uint64_t>(counters.PeakPagefileUsage);
            parentPeakWs = static_cast<std::uint64_t>(counters.PeakWorkingSetSize);
            parentPrivate = static_cast<std::uint64_t>(counters.PrivateUsage);
        }
    }
    ::CloseHandle(pi.hThread);
    ::CloseHandle(pi.hProcess);

    // Control only: simulate unexpected worker output inside the
    // attempt directory (detection is the real scan below).
    if (injectUnexpected) {
        std::string err;
        (void)w60::writeTextExclusive(attemptDir / "unexpected.txt",
                                      "W60 unexpected-output control\n", err);
    }

    // --- Affirmative zero proof while hJob is still open ---
    initialSnap = takeSnap();
    jobQueryPerformed = true;
    observeSnap(initialSnap);
    DrainOutcome drain;
    if (injectQueryFailure) {
        const w59::JobAccounting badAcc = w59::queryJobAccounting(INVALID_HANDLE_VALUE);
        const w59::JobPidList badList = w59::queryJobProcessIdList(INVALID_HANDLE_VALUE);
        injectedGle = badAcc.ok ? badList.gle : badAcc.gle;
        drain = drainToZero(200, kDrainMaxMs);
        finalSnap = drain.finalSnap;
        jobFinalRealZero = drain.finalZero;
        jobFinalRealQueryOk = drain.queryOkFinal;
        jobZeroVerifiedFinal = false;
        jobQueryOkFinal = false;
        jobCleanExitVerified = false;
    } else {
        drain = drainToZero(kGraceMs, kDrainMaxMs);
        finalSnap = drain.finalSnap;
        jobFinalRealZero = drain.finalZero;
        jobFinalRealQueryOk = drain.queryOkFinal;
        jobZeroVerifiedFinal = drain.finalZero;
        jobQueryOkFinal = drain.queryOkFinal;
        jobCleanExitVerified = !timedOut && !setupFailed &&
                               drain.zeroBeforeTermination &&
                               drain.terminatedPids.empty() && terminatedOwned.empty();
        observeSnap(finalSnap);
    }
    jobDrainTimedOut = drain.timedOut;
    jobDrainMs = drain.elapsedMs;
    outlivedPids = drain.outlivedPids;

    // --- Attempt inventory + staged-output verification (hJob open) ---
    {
        bool okList = false;
        attemptEntries = w60::listEntryNames(attemptDir, okList);
        const std::vector<std::string> allowed = {"staged.ply", "worker-report.json",
                                                  "staged.ply.w59tmp"};
        for (const auto& entry : attemptEntries) {
            if (std::find(allowed.begin(), allowed.end(), entry) == allowed.end())
                unexpectedOutput = true;
        }
        if (!okList) unexpectedOutput = true;
    }
    const bool workerExitZero = workerExit == 0;
    if (workerExitZero && !timedOut) {
        contentsExact = w60::entriesExactly(
            attemptEntries, {"staged.ply", "worker-report.json"});
    } else {
        contentsExact = !unexpectedOutput; // subset of allowed names
    }
    if (workerExitZero && w60::isRegularFilePath(stagedPath)) {
        unsigned long gle = 0;
        HANDLE h = w60::openPathHandle(stagedPath, false, gle);
        if (h != nullptr) {
            stagedId = w60::identityOfHandle(h);
            stagedVerified = w60::hashHandle(h, stagedSha, stagedSize) &&
                             stagedId.valid && stagedSize > 0;
            ::CloseHandle(h);
        }
        // The current worker's own report must claim success.
        std::ifstream is(attemptWorkerReport, std::ios::binary);
        std::string reportText((std::istreambuf_iterator<char>(is)),
                               std::istreambuf_iterator<char>());
        const bool reportOk =
            reportText.find("\"ok\": true") != std::string::npos &&
            (reportText.find("W59_OK") != std::string::npos);
        stagedVerified = stagedVerified && reportOk &&
                         w60::identityOfPath(stagedPath, gle) == stagedId;
    }
    destinationAbsentAtDecision = !w60::existsAny(finalAbs);

    w60::Publication2Inputs pub;
    pub.base.workerExitZero = workerExitZero;
    pub.base.timedOut = timedOut;
    pub.base.cleanExitVerified = jobCleanExitVerified;
    pub.base.finalZeroVerified = jobZeroVerifiedFinal;
    pub.base.finalQueryOk = jobQueryOkFinal;
    pub.base.queryFailureInjected = injectQueryFailure;
    pub.base.countersOk = countersOkFlag;
    pub.stagedVerified = stagedVerified;
    pub.attemptContentsExact = contentsExact;
    pub.destinationAbsentAtDecision = destinationAbsentAtDecision;
    pub.publishInjectedFailure = injectPublishFailure;
    pub.unexpectedOutput = unexpectedOutput;
    bool wantPublish = w60::decidePublication2(pub) && !setupFailed;

    // Copy the worker report out CREATE_NEW (whenever the worker
    // wrote one, success or failure — the attempt copy is always
    // preserved too). A failed copy blocks publication.
    if (w60::isRegularFilePath(attemptWorkerReport)) {
        std::string err;
        reportCopied = w60::copyExclusive(attemptWorkerReport, reportExt, err);
        if (!reportCopied) {
            publishError = "report copy failed: " + err;
            wantPublish = false;
        }
    }

    // Control only: hold after staging+verification, before the move
    // (exercises concurrent/colliding publication deterministically).
    if (holdBeforePublishMs > 0 && workerExitZero && stagedVerified) {
        ::Sleep(static_cast<DWORD>(holdBeforePublishMs));
    }
    const bool finalAbsentAfterHold = !w60::existsAny(finalAbs);

    std::string finalStatus;
    int finalExit;
    if (injectPublishFailure && workerExitZero && stagedVerified &&
        jobZeroVerifiedFinal && jobCleanExitVerified && contentsExact &&
        !unexpectedOutput && destinationAbsentAtDecision) {
        finalStatus = "PUBLISH_INJECTED_FAILURE";
        publishError = "injected publish failure after successful staging";
    } else if (wantPublish && !finalAbsentAfterHold) {
        finalStatus = "PUBLISH_COLLISION";
        publishError = "destination appeared before publication (no-replace move refused)";
    } else if (wantPublish) {
        if (w60::moveNoReplace(stagedPath, finalAbs, publishGle)) {
            // Re-verify the published object is the staged object.
            std::string shaEnd;
            std::uint64_t sizeEnd = 0;
            w60::FileId idEnd;
            const bool hashed = w60::hashPath(finalAbs, shaEnd, sizeEnd, idEnd);
            if (hashed && idEnd == stagedId && shaEnd == stagedSha &&
                sizeEnd == stagedSize) {
                published = true;
                publishedSha = shaEnd;
                publishedId = idEnd;
                finalStatus = "PUBLISHED";
            } else {
                finalStatus = "PUBLISH_IDENTITY_MISMATCH";
                publishError = "post-move identity/size/hash mismatch (evidence preserved)";
            }
        } else {
            finalStatus = "PUBLISH_COLLISION";
            publishError = "MoveFileExW(no-replace) gle=" + std::to_string(publishGle);
        }
    }
    if (finalStatus.empty()) {
        if (timedOut) {
            finalStatus = "TIMEOUT";
        } else if (setupFailed) {
            finalStatus = "JOB_SETUP_FAILED";
        } else if (injectQueryFailure) {
            finalStatus = "QUERY_FAILURE_BLOCKED";
        } else if (!workerExitZero) {
            finalStatus = "WORKER_FAILED";
        } else if (unexpectedOutput) {
            finalStatus = "UNEXPECTED_OUTPUT";
        } else if (!jobCleanExitVerified || !jobZeroVerifiedFinal || !jobQueryOkFinal ||
                   drain.terminatedPids.empty() == false || !terminatedOwned.empty()) {
            finalStatus = "CLEANUP_NOT_VERIFIED";
        } else if (!contentsExact) {
            finalStatus = "CONTENTS_MISMATCH";
        } else if (!stagedVerified) {
            finalStatus = "STAGED_UNVERIFIED";
        } else if (!destinationAbsentAtDecision) {
            finalStatus = "DESTINATION_APPEARED";
        } else {
            finalStatus = "PUBLICATION_BLOCKED";
        }
    }
    if (published) {
        finalExit = 0;
    } else if (timedOut) {
        finalExit = 9;
    } else if (finalStatus == "WORKER_FAILED" && (workerExit == 10 || workerExit == 11)) {
        finalExit = static_cast<int>(workerExit);
    } else {
        finalExit = 3;
    }
    if (extraDetail.empty() && !publishError.empty()) extraDetail = publishError;
    ::CloseHandle(hJob);
    hJob = nullptr;
    return finish(finalStatus, extraDetail, finalExit);
}

} // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: w60_runner <genfield|launch|sleeper> ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "genfield") return runGenfield(parseArgs(argc, argv, 2));
        if (mode == "launch") return runLaunch(argc, argv);
        if (mode == "sleeper") {
            const unsigned long ms = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 0;
            ::Sleep(ms);
            return 0;
        }
    } catch (const std::bad_alloc&) {
        std::cerr << "FATAL bad_alloc escaped genfield/launch\n";
        return 10;
    } catch (const std::exception& e) {
        std::cerr << "FATAL exception escaped: " << e.what() << "\n";
        return 3;
    }
    std::cerr << "unknown mode: " << mode
              << " (w60 has no worker mode; the W59 worker is driven by launch)\n";
    return 2;
}
