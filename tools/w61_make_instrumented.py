#!/usr/bin/env python3
"""Generate an allocation-instrumented copy of the pristine W53 overlay
extractor into a fresh D:/ARCMesh/W61-* diag directory.

Read-only w.r.t. the repository: reads
tools/w53_conflict_local/overlay/geometry/marching_cubes.cpp, writes the
instrumented copy under the output directory given as argv[1]. The
instrumentation is (a) a global operator-new live-byte tracker and
(b) Extractor::trackSnapshot() calls at phase boundaries printing live
container capacities. The extraction algorithm is unchanged.

Usage: python tools/w61_make_instrumented.py <out-overlay-dir>
"""
import pathlib
import shutil
import sys

SRC_CPP = pathlib.Path(r"E:\AI\ARCMesh\tools\w53_conflict_local\overlay\geometry\marching_cubes.cpp")
SRC_H = pathlib.Path(r"E:\AI\ARCMesh\tools\w53_conflict_local\overlay\geometry\marching_cubes.h")

TRACKER = r'''
// ---- W61 allocation tracker (instrumented copy only) -----------------------
#include <cstdlib>
#include <new>
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
namespace w61track {
inline long long g_live = 0;
inline long long g_peakSince = 0;
inline long long g_totalAllocs = 0;
inline long long g_totalFrees = 0;
struct Hdr { std::size_t sz; void* raw; std::size_t aligned; };
inline void noteAlloc(std::size_t sz) {
    g_live += static_cast<long long>(sz);
    if (g_live > g_peakSince) g_peakSince = g_live;
    ++g_totalAllocs;
}
inline void noteFree(std::size_t sz) {
    g_live -= static_cast<long long>(sz);
    ++g_totalFrees;
}
inline void* allocImpl(std::size_t sz, std::size_t alignment) {
    if (sz == 0) sz = 1;
    const std::size_t need = sz + sizeof(Hdr) + alignment;
    void* raw = nullptr;
    if (alignment > 16) {
        raw = _aligned_malloc(need, alignment);
    } else {
        raw = std::malloc(need);
    }
    if (raw == nullptr) throw std::bad_alloc();
    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(raw) + sizeof(Hdr);
    std::uintptr_t ptr = (base + alignment - 1) & ~static_cast<std::uintptr_t>(alignment - 1);
    if (alignment <= 16) ptr = (base + 15) & ~static_cast<std::uintptr_t>(15);
    Hdr* h = reinterpret_cast<Hdr*>(ptr) - 1;
    h->sz = sz;
    h->raw = raw;
    h->aligned = alignment > 16 ? 1 : 0;
    noteAlloc(sz);
    return reinterpret_cast<void*>(ptr);
}
inline void freeImpl(void* p) noexcept {
    if (p == nullptr) return;
    Hdr* h = reinterpret_cast<Hdr*>(p) - 1;
    noteFree(h->sz);
    if (h->aligned) _aligned_free(h->raw); else std::free(h->raw);
}
inline std::pair<std::uint64_t, std::uint64_t> procMem() {
    PROCESS_MEMORY_COUNTERS_EX c{};
    c.cb = sizeof(c);
    if (!::GetProcessMemoryInfo(::GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&c), sizeof(c)))
        return {0, 0};
    return {static_cast<std::uint64_t>(c.PrivateUsage), static_cast<std::uint64_t>(c.PeakPagefileUsage)};
}
} // namespace w61track

void* operator new(std::size_t sz) { return w61track::allocImpl(sz, 16); }
void* operator new[](std::size_t sz) { return w61track::allocImpl(sz, 16); }
void* operator new(std::size_t sz, const std::nothrow_t&) noexcept {
    try { return w61track::allocImpl(sz, 16); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t sz, const std::nothrow_t&) noexcept {
    try { return w61track::allocImpl(sz, 16); } catch (...) { return nullptr; }
}
void* operator new(std::size_t sz, std::align_val_t a) { return w61track::allocImpl(sz, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t sz, std::align_val_t a) { return w61track::allocImpl(sz, static_cast<std::size_t>(a)); }
void* operator new(std::size_t sz, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return w61track::allocImpl(sz, static_cast<std::size_t>(a)); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t sz, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return w61track::allocImpl(sz, static_cast<std::size_t>(a)); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept { w61track::freeImpl(p); }
void operator delete[](void* p) noexcept { w61track::freeImpl(p); }
void operator delete(void* p, std::size_t) noexcept { w61track::freeImpl(p); }
void operator delete[](void* p, std::size_t) noexcept { w61track::freeImpl(p); }
void operator delete(void* p, std::align_val_t) noexcept { w61track::freeImpl(p); }
void operator delete[](void* p, std::align_val_t) noexcept { w61track::freeImpl(p); }
// ----------------------------------------------------------------------------
'''

TRACK_METHOD = r'''
    void trackSnapshot(const char* label, long long extraBytes = -1,
                       long long extraCount = -1) const
    {
        long long loopPayload = 0;
        for (const auto& r : storedLoops_) {
            loopPayload += static_cast<long long>(r.loopEdges.capacity() * sizeof(int));
            loopPayload += static_cast<long long>(r.verts.capacity() * sizeof(std::uint32_t));
            loopPayload += static_cast<long long>(r.keys.capacity() * sizeof(EdgeKey));
        }
        const auto pm = w61track::procMem();
        std::fprintf(stderr,
            "TRACK label=%s liveAlloc=%lld peakSinceLast=%lld totalAllocs=%lld totalFrees=%lld "
            "procPrivate=%llu procPeakPrivate=%llu "
            "cellsCapBytes=%lld extractedCells=%lld storedLoops=%lld loopRecordBytes=%lld loopPayloadBytes=%lld "
            "vertexIds=%lld verticesCapBytes=%lld trianglesCapBytes=%lld extraBytes=%lld extraCount=%lld "
            "sizeofLoopRecord=%llu sizeofTriChoice=%llu sizeofScoredTri=%llu sizeofCellRecord=%llu sizeofMeshVertex=%llu sizeofEdgeKey=%llu\n",
            label, w61track::g_live, w61track::g_peakSince, w61track::g_totalAllocs, w61track::g_totalFrees,
            static_cast<unsigned long long>(pm.first), static_cast<unsigned long long>(pm.second),
            static_cast<long long>(cells_.capacity() * sizeof(CellRecord)),
            static_cast<long long>(extractedCells_.size()),
            static_cast<long long>(storedLoops_.size()),
            static_cast<long long>(storedLoops_.size() * sizeof(LoopRecord)),
            loopPayload,
            static_cast<long long>(vertexIds_.size()),
            static_cast<long long>(vertices_.capacity() * sizeof(MeshVertex)),
            static_cast<long long>(triangles_.capacity() * sizeof(std::array<std::uint32_t, 3>)),
            extraBytes, extraCount,
            static_cast<unsigned long long>(sizeof(LoopRecord)),
            static_cast<unsigned long long>(sizeof(TriChoice)),
            static_cast<unsigned long long>(sizeof(ScoredTri)),
            static_cast<unsigned long long>(sizeof(CellRecord)),
            static_cast<unsigned long long>(sizeof(MeshVertex)),
            static_cast<unsigned long long>(sizeof(EdgeKey)));
        w61track::g_peakSince = w61track::g_live;
    }
'''

# The snapshot method references cells_ via a local alias trick: the W53
# Extractor keeps pass-1 cells in a local vector inside run(), not a member.
# We therefore add a member mirror set at pass 1 (capacity only).
MEMBER_ANCHOR = "    std::vector<LoopRecord> storedLoops_;"
MEMBER_REPL = MEMBER_ANCHOR + "\n    std::vector<CellRecord> cells_; // W61 instr mirror (capacity accounting only)"


def patch(text: str) -> str:
    def rep(old: str, new: str, count: int = 1) -> None:
        nonlocal text
        found = text.count(old)
        assert found >= count, f"anchor not found ({found}): {old[:80]!r}"
        text = text.replace(old, new, count)

    # 1. Tracker after the includes, before namespace arcmesh.
    rep("namespace arcmesh {\nnamespace {",
        TRACKER + "\nnamespace arcmesh {\nnamespace {")
    # tracker uses std::fprintf: ensure <cstdio>
    rep("#include <cstdint>", "#include <cstdint>\n#include <cstdio>", 1)
    # 2. Mirror member for cells capacity accounting.
    rep(MEMBER_ANCHOR, MEMBER_REPL)
    # 3. trackSnapshot method: insert before run() declaration site marker.
    rep("    [[nodiscard]] Mesh run();",
        TRACK_METHOD + "\n    [[nodiscard]] Mesh run();")
    # 4. Pass 1: mirror capacity (assign cells_ = cells at sort point is a
    #    copy; instead record capacity by swapping a copy is avoided: we set
    #    cells_ capacity via reserve+resize only for accounting AFTER pass1,
    #    then clear it so the measured allocation excludes the mirror copy.
    #    Simpler honest accounting: report the local vector capacity in the
    #    snapshot call below via an extra value computed at that site.
    rep("    // Pass two in a canonical cell order",
        "    trackSnapshot(\"pass1_cells\", static_cast<long long>(cells.capacity() * sizeof(CellRecord)), static_cast<long long>(cells.size()));\n"
        "    // Pass two in a canonical cell order")
    # 5. After pass 2, before resolve.
    rep("    if (options_.conflictLocalTriangulation) {\n        resolveStoredLoops();",
        "    trackSnapshot(\"pass2_stored\");\n    if (options_.conflictLocalTriangulation) {\n        resolveStoredLoops();")
    # 6. resolve entry.
    rep("void Extractor::resolveStoredLoops()\n{",
        "void Extractor::resolveStoredLoops()\n{\n    trackSnapshot(\"resolve_entry\");")
    # 7. After feasible domain loop, before conflict block.
    rep("    // Conflict loops: enumerate every triangulation, cluster loops that can",
        "    { long long b=0,c=0; for (const auto& e : refinementDomains) { c += (long long)e.second.size(); for (const auto& s : e.second) { b += (long long)sizeof(ScoredTri); b += (long long)(s.diagPos.capacity()*sizeof(std::pair<int,int>) + s.sfKeys.capacity()*sizeof(std::pair<EdgeKey,EdgeKey>)); } } trackSnapshot(\"resolve_feasible_domains\", b, c); }\n"
        "    // Conflict loops: enumerate every triangulation, cluster loops that can")
    # 8. Before neighbour refinement block (owners not yet built).
    rep("    // Neighbour-aware refinement (changed-candidate loops only): re-choose",
        "    trackSnapshot(\"resolve_before_refine\");\n"
        "    // Neighbour-aware refinement (changed-candidate loops only): re-choose")
    # 9. After owners map built (before RefineCost struct).
    rep("        struct RefineCost {",
        "        { long long b=0; for (const auto& e : owners) { b += (long long)(sizeof(std::pair<EdgeKey,EdgeKey>) + e.second.capacity()*sizeof(LoopEdgeOwner)); } trackSnapshot(\"refine_owners\", b, (long long)owners.size()); }\n"
        "        struct RefineCost {")
    # 10. Before emitStoredLoops definition.
    rep("void Extractor::emitStoredLoops()\n{",
        "void Extractor::emitStoredLoops()\n{\n    trackSnapshot(\"emit_entry\");")
    # 11. Remap start.
    rep("    // Sort/reduce/remap: vertices were created in cell order, so rebuild them in",
        "    trackSnapshot(\"remap_start\");\n"
        "    // Sort/reduce/remap: vertices were created in cell order, so rebuild them in")
    return text


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: w61_make_instrumented.py <out-overlay-dir>")
        return 2
    out = pathlib.Path(sys.argv[1])
    geom = out / "geometry"
    geom.mkdir(parents=True, exist_ok=True)
    text = SRC_CPP.read_text(encoding="utf-8")
    patched = patch(text)
    (geom / "marching_cubes.cpp").write_text(patched, encoding="utf-8", newline="\n")
    shutil.copyfile(SRC_H, geom / "marching_cubes.h")
    print(f"INSTRUMENTED overlay written to {geom} (cpp bytes={len(patched)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
