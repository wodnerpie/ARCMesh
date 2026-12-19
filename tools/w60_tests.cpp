// W60 publication-hardening unit tests (evaluation only).
// Usage: w60_tests <freshWorkDirUnderD_W60>   (all writes stay under it;
// nothing is ever deleted — evidence is preserved for inspection)
// Exit 0 iff every check passes. Covers: SHA-256 vectors (via the W59
// header), file identity + hardlink aliasing, exclusive creation,
// no-replace publication moves (winner/loser semantics), fresh
// attempt-directory creation, stale-sibling detection, attempt
// inventory exactness, the extended publication decision, plus
// retained W59 seams (combine parity, fault classifier, Job query
// helpers) reused through w60_bounded.hpp -> w59_bounded.hpp.
#include "w60_bounded.hpp"

#include "geometry/analytic_field.h"
#include "geometry/mesh_audit.h"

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

std::string readAll(const std::filesystem::path& p)
{
    std::ifstream is(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>());
}

arcmesh::FusionResult smallSphereField()
{
    arcmesh::SampleOptions so;
    so.voxelSize = 0.05;
    return arcmesh::sampleField(arcmesh::sphereField({0.11, -0.07, 0.03}, 0.62),
                                arcmesh::centeredWindow({0.11, -0.07, 0.03}, 48, 0.05), so);
}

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
    if (argc < 2) { std::cerr << "usage: w60_tests <workDir>\n"; return 2; }
    const std::filesystem::path workDir = argv[1];
    std::error_code ec;
    std::filesystem::create_directories(workDir, ec);
    if (ec || !w60::isDirectoryPath(workDir)) {
        std::cerr << "workDir not usable: " << workDir.string() << "\n";
        return 2;
    }
    w59::precommitStack();
    bool startListOk = false;
    if (!w60::listEntryNames(workDir, startListOk).empty()) {
        // Non-empty fresh-dir assumption is advisory only (a first run
        // in a fresh dir has no entries); never delete anything.
        std::cout << "DIAG workDir non-empty at start (preserved as-is)\n";
    }

    // 0. SHA-256 known-answer vectors (W59 header).
    {
        const std::string empty = w59::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>(""), 0);
        const std::string abc = w59::Sha256::hashBytesHex(
            reinterpret_cast<const std::uint8_t*>("abc"), 3);
        check(empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" &&
                  abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
              "0 SHA256 known-answer vectors");
    }

    // 1. Exclusive write: second CREATE_NEW fails, original intact.
    {
        const auto f = workDir / "exclusive.txt";
        std::string err;
        const bool first = w60::writeTextExclusive(f, "first-bytes", err);
        const bool second = w60::writeTextExclusive(f, "overwrite-attempt", err);
        check(first && !second && readAll(f) == "first-bytes",
              "1 writeTextExclusive: second create refused, bytes intact");
    }

    // 2. File identity: stable per file, distinct across files,
    //    hardlink alias detected by identity.
    {
        const auto a = workDir / "id_a.bin";
        const auto b = workDir / "id_b.bin";
        const auto link = workDir / "id_a_hardlink.bin";
        std::string err;
        w60::writeTextExclusive(a, "AAA", err);
        w60::writeTextExclusive(b, "BBB", err);
        unsigned long gle = 0;
        const w60::FileId ia = w60::identityOfPath(a, gle);
        const w60::FileId ia2 = w60::identityOfPath(a, gle);
        const w60::FileId ib = w60::identityOfPath(b, gle);
        const BOOL linked = ::CreateHardLinkW(link.wstring().c_str(),
                                              a.wstring().c_str(), nullptr);
        const w60::FileId il = w60::identityOfPath(link, gle);
        check(ia.valid && ia == ia2 && ib.valid && ia != ib,
              "2 file identity stable per object, distinct across objects");
        check(linked && il == ia && w60::pathsAlias(a, link),
              "2 hardlink is an alias by file identity");
        check(w60::pathsAlias(a, a) && !w60::pathsAlias(a, b) &&
                  w60::pathsAlias(a, workDir / ".\\id_a.bin"),
              "2 path alias: self and dot-spelling alias, sibling does not");
        check(w60::pathsAlias(workDir / "missing1.bin", workDir / "missing1.bin") &&
                  !w60::pathsAlias(workDir / "missing1.bin", workDir / "missing2.bin"),
              "2 path alias for not-yet-created siblings");
        std::string sha;
        std::uint64_t size = 0;
        w60::FileId idh;
        check(w60::hashPath(a, sha, size, idh) && size == 3 && idh == ia &&
                  sha == w59::Sha256::hashBytesHex(
                      reinterpret_cast<const std::uint8_t*>("AAA"), 3),
              "2 hashPath matches in-memory SHA-256");
    }

    // 3. Fresh attempt directories: distinct, exclusive, never reused.
    {
        std::filesystem::path d1, d2, d3;
        std::string err;
        const bool ok1 = w60::createFreshAttemptDir(workDir, "final.ply", d1, err);
        const bool ok2 = w60::createFreshAttemptDir(workDir, "final.ply", d2, err);
        const bool ok3 = w60::createFreshAttemptDir(workDir, "final.ply", d3, err);
        check(ok1 && ok2 && ok3 && d1 != d2 && d2 != d3 && d1 != d3 &&
                  w60::isDirectoryPath(d1) && w60::isDirectoryPath(d2) &&
                  w60::isDirectoryPath(d3),
              "3 createFreshAttemptDir: three distinct fresh directories");
        check(d1.filename().string().rfind(".w60attempt-", 0) == 0 &&
                  w60::pathIsInsideDir(d1 / "staged.ply", d1) &&
                  !w60::pathIsInsideDir(workDir / "x.bin", d1),
              "3 attempt dir naming + inside-dir predicate");
    }

    // 4. No-replace move: winner/loser semantics, both artifacts kept.
    {
        const auto src = workDir / "move_src.bin";
        const auto dst = workDir / "move_dst.bin";
        const auto src2 = workDir / "move_src2.bin";
        std::string err;
        w60::writeTextExclusive(src, "winner-bytes", err);
        w60::writeTextExclusive(src2, "loser-bytes", err);
        unsigned long gle = 0;
        const w60::FileId idBefore = w60::identityOfPath(src, gle);
        const bool moved = w60::moveNoReplace(src, dst, gle);
        const w60::FileId idAfter = w60::identityOfPath(dst, gle);
        check(moved && !w60::existsAny(src) && idBefore == idAfter &&
                  readAll(dst) == "winner-bytes",
              "4 moveNoReplace publishes with identity preserved");
        const bool loserMoved = w60::moveNoReplace(src2, dst, gle);
        check(!loserMoved && gle == ERROR_ALREADY_EXISTS && readAll(dst) == "winner-bytes" &&
                  readAll(src2) == "loser-bytes",
              "4 losing move fails ALREADY_EXISTS, winner intact, loser preserved");
    }

    // 5. Exclusive copy: refuses existing destination, content intact.
    {
        const auto src = workDir / "copy_src.txt";
        const auto dst = workDir / "copy_dst.txt";
        std::string err;
        w60::writeTextExclusive(src, "copy-me", err);
        w60::FileId idc;
        const bool okCopy = w60::copyExclusive(src, dst, err, &idc);
        const bool again = w60::copyExclusive(src, dst, err);
        unsigned long gle = 0;
        check(okCopy && idc.valid && idc == w60::identityOfPath(dst, gle) && !again &&
                  readAll(dst) == "copy-me" && readAll(src) == "copy-me",
              "5 copyExclusive: CREATE_NEW once, second refused, both intact");
    }

    // 6. Stale-sibling detection (.w59stage/.w59tmp/.w60stage/.w60tmp).
    {
        const auto fin = workDir / "stale_final.ply";
        std::string which;
        bool found = w60::staleSiblingExists(fin, which);
        std::string err;
        w60::writeTextExclusive(std::filesystem::path(fin.string() + ".w59stage"),
                                "stale", err);
        const bool foundStage = w60::staleSiblingExists(fin, which);
        check(!found && foundStage &&
                  which == std::filesystem::path(fin.string() + ".w59stage").string() &&
                  readAll(std::filesystem::path(fin.string() + ".w59stage")) == "stale",
              "6 staleSiblingExists detects .w59stage and leaves it intact");
    }

    // 7. Attempt inventory exactness.
    {
        std::filesystem::path dir;
        std::string err;
        w60::createFreshAttemptDir(workDir, "inv.ply", dir, err);
        bool okList = false;
        auto names = w60::listEntryNames(dir, okList);
        check(okList && names.empty(), "7 fresh attempt dir is empty");
        w60::writeTextExclusive(dir / "staged.ply", "PLY", err);
        w60::writeTextExclusive(dir / "worker-report.json", "{}", err);
        names = w60::listEntryNames(dir, okList);
        check(okList &&
                  w60::entriesExactly(names, {"staged.ply", "worker-report.json"}),
              "7 inventory exactly {staged.ply, worker-report.json}");
        w60::writeTextExclusive(dir / "unexpected.txt", "x", err);
        names = w60::listEntryNames(dir, okList);
        check(okList &&
                  !w60::entriesExactly(names, {"staged.ply", "worker-report.json"}),
              "7 unexpected entry breaks exactness");
    }

    // 8. Extended publication decision truth table.
    {
        w60::Publication2Inputs good;
        good.base.workerExitZero = true;
        good.base.cleanExitVerified = true;
        good.base.finalZeroVerified = true;
        good.base.finalQueryOk = true;
        good.base.countersOk = true;
        good.stagedVerified = true;
        good.attemptContentsExact = true;
        good.destinationAbsentAtDecision = true;
        bool allBlocked = w60::decidePublication2(good);
        w60::Publication2Inputs v;
        v = good; v.base.workerExitZero = false;              allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.base.timedOut = true;                     allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.base.cleanExitVerified = false;           allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.base.finalZeroVerified = false;           allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.base.finalQueryOk = false;                allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.base.queryFailureInjected = true;         allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.base.countersOk = false;                  allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.stagedVerified = false;                   allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.attemptContentsExact = false;             allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.destinationAbsentAtDecision = false;      allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.publishInjectedFailure = true;            allBlocked = allBlocked && !w60::decidePublication2(v);
        v = good; v.unexpectedOutput = true;                  allBlocked = allBlocked && !w60::decidePublication2(v);
        check(allBlocked, "8 decidePublication2: all-good publishes, each single failure blocks");
    }

    // 9. Retained W59 seams: combine parity + fault classifier.
    {
        const auto field = smallSphereField();
        w56::Options opts;
        opts.extract.conflictLocalTriangulation = true;
        opts.orientEnabled = true;
        opts.orientExtraBytesBudget = 1ull << 30;
        w59::Telemetry telem;
        w59::Hooks hooks;
        w59::StageControl ctrl;
        const w59::BoundedResult br =
            w59::combineBounded(field, opts, nullptr, nullptr, telem, hooks, &ctrl);
        const w56::Result ref = w56::combine(field, opts);
        check(br.ok && ref.ok && br.mesh.triangles == ref.mesh.triangles &&
                  br.mesh.vertices.size() == ref.mesh.vertices.size(),
              "9 retained W59 combineBounded == w56::combine");
        FaultProbe fp;
        faultRun(&fp);
        check(fp.status == 4 && fp.cap.code == 0xC0000005UL &&
                  std::string(w59::classifyShieldCode(fp.status, true, w59::Stage::Orient)) ==
                      w59::kFailHardwareFault,
              "9 retained fault classification: SEH is HARDWARE_FAULT, never a cap code");
    }

    // 10. Retained W59 Job query helpers (invalid handle never passes).
    {
        const w59::JobAccounting badAcc = w59::queryJobAccounting(INVALID_HANDLE_VALUE);
        const w59::JobPidList badList = w59::queryJobProcessIdList(INVALID_HANDLE_VALUE);
        check(!badAcc.ok && badAcc.gle == ERROR_INVALID_HANDLE && !badList.ok &&
                  badList.gle == ERROR_INVALID_HANDLE,
              "10 invalid-handle Job queries fail explicitly");
    }

    // 11. Volume agreement: attempt dir and a sibling share a volume.
    {
        std::filesystem::path dir;
        std::string err;
        w60::createFreshAttemptDir(workDir, "vol.ply", dir, err);
        unsigned long gle = 0;
        const w60::FileId a = w60::identityOfPath(dir, gle);
        const w60::FileId b = w60::identityOfPath(workDir, gle);
        check(a.valid && b.valid && a.volume == b.volume &&
                  w60::volumeSerialOfPath(workDir / "notyet.ply") == a.volume,
              "11 same-volume proof for attempt dir and destination parent");
    }

    std::cout << "checks=" << checks << " failures=" << failures << "\n";
    std::cout << (failures == 0 ? "ALL PASS\n" : "FAILURES\n");
    return failures == 0 ? 0 : 1;
}
