#!/usr/bin/env python3
"""W82 connectivity-overlay generator (evaluation only): derive the isolated
mesh-connectivity-guarded Catmull-Rom bake overlay and the ID-recording raster
overlay from the production sources by exact anchored replacements, reusing
the W79 generator's anchors and Catmull-Rom insert by reference
(tools/w79_gen_overlay.py, unchanged; imported, never copied). Nothing in the
repository is modified; overlays and diffs are written under the caller's
(fresh W82) root:

  <root>/overlay/bake_conn.cpp        connectivity bake (+ .diff)
  <root>/overlay/raster_id.cpp        ID-recording raster (+ .diff)
  <root>/overlay/include/geometry/raster.h   RenderedView::triangleId
  <root>/overlay/include/geometry/bake.h     BakeSourceView::triangleIdMap

Raster overlay (measurement-only): the production rasteriser
(src/geometry/raster.cpp) is copied byte-for-byte except three ADDITIVE
anchored insertions: the winner-triangle vector is initialised alongside
coverage, and at the single site where a fragment wins the pixel
(`view.depth[index] = depth; view.coverage[index] = 1;`) the winning
`triangleIndex` is recorded into `view.triangleId[index]`. No depth, coverage,
shading or culling line is altered (the generator asserts the raster diff
contains zero removed lines), so depth/coverage are unchanged by construction;
tools/w82_raster_check.cpp additionally proves byte equality against a
production-raster build at run time.

Bake overlay (the single W82 candidate): original separable Catmull-Rom
(a = -0.5, the W79 insert verbatim) at level 0 only, and only when every tap
of the 4x4 neighbourhood carries, in the source view's production depth map
and alongside it the raster winner triangle ID, a valid finite positive depth
whose winner triangle is LOCALLY linked to the current baked sourceTriangle
(src/geometry/bake.cpp) by a bounded shared-edge walk in the actual mesh:
at most kConnMaxHops undirected manifold edges, every crossed edge shared by
exactly two non-degenerate triangles whose geometric normals agree within
kConnMinNormalDot (cos 40 deg). Boundary, non-manifold (>2 triangles) and
folded edges are absent from the walk graph, so a same-connected component
joined only through a distant or folded hinge does NOT link its taps; a
continuous curved finely-triangulated surface links through its smooth
neighbour facets. Any other level-0 read -- border, missing depth or ID map,
camera-grid mismatch, invalid/bad tap depth, missing/invalid winner ID, or a
winner with no such local walk -- falls back to exact production
sampleBilinear. Levels >= 1 always use production bilinear. Adjacency is
built once per bakeTexture call from the mesh (the timed preprocessing; its
CSR + ID-map bytes are accounted in the probe). No analytic truth, alpha,
masks or component ids enter the selection: only the production depth/ID maps
and the mesh triangles already in bakeTexture.

Usage:
  python tools/w82_gen_overlay.py --bake src/geometry/bake.cpp \
      --raster src/geometry/raster.cpp --outdir D:/ARCMesh/W82-.../overlay
Exit: 0 wrote overlays, 2 anchor mismatch (fail closed).
"""
import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w79_gen_overlay as w79  # noqa: E402  (unchanged; anchors + CR insert reused)

NEW_SAMPLE_CONN = (
    "                    Vec3 colour;\n"
    "                    // W82 candidate overlay: connectivity-guarded\n"
    "                    // Catmull-Rom at level 0 only (every 4x4 tap's\n"
    "                    // production raster winner triangle must be linked\n"
    "                    // to sourceTriangle by a bounded smooth shared-edge\n"
    "                    // walk in the mesh); exact production bilinear\n"
    "                    // otherwise and at every other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? sampleConnectivityGuardedCatmullRom(\n"
    "                                  view, level.image, levelU, levelV,\n"
    "                                  sourceTriangle, connAdjacency, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)

BAKE_TEXTURE_ANCHOR = (
    "    if (texture.texelCount() == 0 || layout.triangles.empty()) {\n"
    "        return finish();\n"
    "    }\n"
)
BAKE_TEXTURE_INSERT = (
    "    // W82 candidate overlay: mesh adjacency for the connectivity guard,\n"
    "    // built once per bake from the production mesh (counted in the paired\n"
    "    // bake timing as preprocessing).\n"
    "    ConnAdjacency connAdjacency = buildConnectivityAdjacency(mesh);\n"
)

INSERT_CONN = w79.INSERT_CR + r'''// W82 candidate guard (tools/w82_gen_overlay.py): local shared-edge
// connectivity continuity against the production raster winner IDs.
//
// buildConnectivityAdjacency walks the ACTUAL mesh triangles: an undirected
// vertex-pair edge is a walk step only when exactly two triangles share it
// (manifold), both are non-degenerate (sin of the corner angle >=
// kConnMinSinTriangle, the W81 plane gate value), and their geometric unit
// normals (cross products of the triangle edges, never the smoothed vertex
// normals) satisfy dot >= kConnMinNormalDot = cos(40 deg). Boundary edges
// (one triangle), non-manifold edges (three or more) and folded edges are
// therefore absent from the graph by construction. connLocallyLinked is a
// bounded breadth-first walk (<= kConnMaxHops steps; generation-stamped
// visited marks keep it linear in the ball size, and a manifold triangle
// has at most one neighbour per edge, so the radius-6 ball (~127 nodes on
// a triangular lattice) is far below the fixed queue buffer; overflow
// conservatively refuses). The sampler also memoises link results per
// distinct winner within one 4x4 footprint (implementation detail only;
// decisions are identical to the plain walk the probe replicates). A tap
// is accepted only when its raster winner links to the current baked
// sourceTriangle this way -- global connected-component membership alone
// never suffices, because a component joined away from the footprint (or
// solely through a folded hinge) has no such bounded smooth walk.
constexpr std::uint32_t kConnMaxHops = 6;
constexpr double kConnMinSinTriangle = 1e-3;
constexpr double kConnMinNormalDot = 0.7660444431189780364; // cos(40 degrees)

struct ConnAdjacency {
    std::vector<std::uint32_t> offsets;    // triangles + 1, CSR row starts
    std::vector<std::uint32_t> neighbours; // directed smooth-manifold steps
    std::vector<std::uint8_t> usable;      // per-triangle non-degenerate flag
    // BFS scratch (single-threaded bake): generation-stamped visited marks.
    std::vector<std::uint32_t> visitStamps;
    std::uint32_t visitGeneration = 0;
};

[[nodiscard]] ConnAdjacency buildConnectivityAdjacency(const Mesh& mesh)
{
    ConnAdjacency adjacency;
    const std::size_t triCount = mesh.triangles.size();
    adjacency.offsets.assign(triCount + 1, 0);
    adjacency.usable.assign(triCount, 0);
    adjacency.visitStamps.assign(triCount, 0);
    std::vector<Vec3> unitNormals(triCount);
    for (std::size_t t = 0; t < triCount; ++t) {
        const auto& tri = mesh.triangles[t];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 edge1 = mesh.vertices[tri[1]].position - mesh.vertices[tri[0]].position;
        const Vec3 edge2 = mesh.vertices[tri[2]].position - mesh.vertices[tri[0]].position;
        const Vec3 planeNormal = cross(edge1, edge2);
        const double edgeLengths = norm(edge1) * norm(edge2);
        const double normalLength = norm(planeNormal);
        if (!(edgeLengths > 0.0) || !(normalLength > 0.0) ||
            !std::isfinite(normalLength) ||
            normalLength / edgeLengths < kConnMinSinTriangle) {
            continue;
        }
        adjacency.usable[t] = 1;
        unitNormals[t] = planeNormal / normalLength;
    }
    struct EdgeEntry {
        std::uint32_t lo = 0;
        std::uint32_t hi = 0;
        std::uint32_t tri = 0;
    };
    std::vector<EdgeEntry> edges;
    edges.reserve(triCount * 3);
    for (std::size_t t = 0; t < triCount; ++t) {
        const auto& tri = mesh.triangles[t];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        for (std::size_t corner = 0; corner < 3; ++corner) {
            const std::uint32_t a = tri[corner];
            const std::uint32_t b = tri[(corner + 1) % 3];
            if (a == b) {
                continue;
            }
            edges.push_back({std::min(a, b), std::max(a, b),
                             static_cast<std::uint32_t>(t)});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
        if (lhs.lo != rhs.lo) return lhs.lo < rhs.lo;
        if (lhs.hi != rhs.hi) return lhs.hi < rhs.hi;
        return lhs.tri < rhs.tri;
    });
    std::vector<std::pair<std::uint32_t, std::uint32_t>> directed;
    for (std::size_t begin = 0; begin < edges.size();) {
        std::size_t end = begin + 1;
        while (end < edges.size() && edges[end].lo == edges[begin].lo &&
               edges[end].hi == edges[begin].hi) {
            ++end;
        }
        if (end - begin == 2) {
            const std::uint32_t i = edges[begin].tri;
            const std::uint32_t j = edges[begin + 1].tri;
            if (i != j && adjacency.usable[i] != 0 && adjacency.usable[j] != 0 &&
                dot(unitNormals[i], unitNormals[j]) >= kConnMinNormalDot) {
                directed.push_back({i, j});
                directed.push_back({j, i});
            }
        }
        begin = end;
    }
    for (const auto& step : directed) {
        ++adjacency.offsets[step.first + 1];
    }
    for (std::size_t t = 0; t < triCount; ++t) {
        adjacency.offsets[t + 1] += adjacency.offsets[t];
    }
    adjacency.neighbours.assign(directed.size(), 0);
    std::vector<std::uint32_t> cursor(adjacency.offsets.begin(), adjacency.offsets.end() - 1);
    for (const auto& step : directed) {
        adjacency.neighbours[cursor[step.first]++] = step.second;
    }
    return adjacency;
}

[[nodiscard]] bool connLocallyLinked(ConnAdjacency& adjacency,
                                     std::uint32_t anchor, std::uint32_t winner)
{
    if (anchor >= adjacency.usable.size() || winner >= adjacency.usable.size() ||
        adjacency.usable[anchor] == 0 || adjacency.usable[winner] == 0) {
        return false;
    }
    if (anchor == winner) {
        return true;
    }
    if (adjacency.visitStamps.size() != adjacency.usable.size()) {
        return false; // no scratch: refuse rather than walk unbounded
    }
    if (++adjacency.visitGeneration == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(adjacency.visitStamps.begin(), adjacency.visitStamps.end(), 0);
        adjacency.visitGeneration = 1;
    }
    const std::uint32_t generation = adjacency.visitGeneration;
    constexpr std::size_t kBuffer = 1024;
    std::uint32_t queue[kBuffer];
    std::uint32_t dist[kBuffer];
    std::size_t head = 0;
    std::size_t tail = 0;
    queue[tail] = anchor;
    dist[tail] = 0;
    ++tail;
    adjacency.visitStamps[anchor] = generation;
    while (head < tail) {
        const std::uint32_t node = queue[head];
        const std::uint32_t nodeDist = dist[head];
        ++head;
        if (nodeDist >= kConnMaxHops) {
            continue;
        }
        for (std::uint32_t slot = adjacency.offsets[node];
             slot < adjacency.offsets[node + 1]; ++slot) {
            const std::uint32_t next = adjacency.neighbours[slot];
            if (next == winner) {
                return true;
            }
            if (adjacency.visitStamps[next] == generation) {
                continue;
            }
            if (tail >= kBuffer) {
                return false; // conservative: never accept on an unbounded walk
            }
            adjacency.visitStamps[next] = generation;
            queue[tail] = next;
            dist[tail] = nodeDist + 1;
            ++tail;
        }
    }
    return false;
}

// W82 connectivity-guarded Catmull-Rom: used only when EVERY tap of the 4x4
// neighbourhood has a valid finite positive production depth AND a raster
// winner triangle ID locally linked to sourceTriangle as above. Any failure
// -- border, null depth/ID map, camera-grid mismatch, invalid anchor, or the
// first failing tap in row-major order -- falls back to exact production
// sampleBilinear, so the guard can only turn a Catmull-Rom read into the
// production bilinear read.
[[nodiscard]] bool sampleConnectivityGuardedCatmullRom(const BakeSourceView& view,
                                                       const LinearImage& image, double u,
                                                       double v,
                                                       std::uint32_t sourceTriangle,
                                                       ConnAdjacency& adjacency,
                                                       Vec3& colour)
{
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return false;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kSampleEdgeEpsilon || v < -kSampleEdgeEpsilon || u > maxX + kSampleEdgeEpsilon ||
        v > maxY + kSampleEdgeEpsilon) {
        return false;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::int64_t>(std::floor(u));
    const auto y0 = static_cast<std::int64_t>(std::floor(v));
    if (x0 < 1 || y0 < 1 || x0 + 2 > static_cast<std::int64_t>(image.width) - 1 ||
        y0 + 2 > static_cast<std::int64_t>(image.height) - 1) {
        return sampleBilinear(image, u, v, colour);
    }
    if (view.depthMap == nullptr || view.triangleIdMap == nullptr ||
        view.camera.width != image.width || view.camera.height != image.height) {
        return sampleBilinear(image, u, v, colour);
    }
    if (sourceTriangle >= adjacency.usable.size() ||
        adjacency.usable[sourceTriangle] == 0) {
        return sampleBilinear(image, u, v, colour);
    }
    // Per-footprint memo: distinct winners repeat across the 16 taps; the
    // link result for a winner is a pure function of (anchor, winner).
    std::uint32_t memoWinner[16];
    bool memoLinked[16];
    std::size_t memoCount = 0;
    for (std::int64_t ty = y0 - 1; ty <= y0 + 2; ++ty) {
        for (std::int64_t tx = x0 - 1; tx <= x0 + 2; ++tx) {
            const std::size_t tapIndex = static_cast<std::size_t>(ty) * view.camera.width +
                                         static_cast<std::size_t>(tx);
            const SweepPixel& entry = view.depthMap[tapIndex];
            if (!entry.valid) {
                return sampleBilinear(image, u, v, colour);
            }
            const double tapDepth = entry.depth;
            if (!std::isfinite(tapDepth) || !(tapDepth > 0.0)) {
                return sampleBilinear(image, u, v, colour);
            }
            const std::uint32_t winner = view.triangleIdMap[tapIndex];
            if (winner == std::numeric_limits<std::uint32_t>::max() ||
                winner >= adjacency.usable.size() || adjacency.usable[winner] == 0) {
                return sampleBilinear(image, u, v, colour);
            }
            bool linked = false;
            bool memoHit = false;
            for (std::size_t mi = 0; mi < memoCount; ++mi) {
                if (memoWinner[mi] == winner) {
                    linked = memoLinked[mi];
                    memoHit = true;
                    break;
                }
            }
            if (!memoHit) {
                linked = connLocallyLinked(adjacency, sourceTriangle, winner);
                if (memoCount < 16) {
                    memoWinner[memoCount] = winner;
                    memoLinked[memoCount] = linked;
                    ++memoCount;
                }
            }
            if (!linked) {
                return sampleBilinear(image, u, v, colour);
            }
        }
    }
    return sampleCatmullRom(image, u, v, colour);
}

'''

RASTER_H_ANCHOR = "    std::vector<std::uint8_t> coverage; // 1 = a triangle covered the pixel\n"
RASTER_H_REPLACEMENT = (
    RASTER_H_ANCHOR +
    "    std::vector<std::uint32_t> triangleId; // W82 overlay only: winning source\n"
    "                                           // triangle per pixel, UINT32_MAX = empty\n"
)

BAKE_H_ANCHOR = (
    "    const SweepPixel* depthMap = nullptr;\n"
    "    const float* confidence = nullptr; // optional per-pixel confidence in [0, 1]\n"
)
BAKE_H_REPLACEMENT = (
    "    const SweepPixel* depthMap = nullptr;\n"
    "    // W82 overlay only: winning source triangle per pixel in the same grid\n"
    "    // as depthMap (UINT32_MAX = no coverage); required by the connectivity\n"
    "    // guard, null falls back to bilinear exactly like a null depth map.\n"
    "    const std::uint32_t* triangleIdMap = nullptr;\n"
    "    const float* confidence = nullptr; // optional per-pixel confidence in [0, 1]\n"
)

RASTER_INIT_ANCHOR = "    view.coverage.assign(pixelCount, 0);\n"
RASTER_INIT_REPLACEMENT = (
    RASTER_INIT_ANCHOR +
    "    view.triangleId.assign(pixelCount, std::numeric_limits<std::uint32_t>::max());\n"
)
RASTER_WIN_ANCHOR = (
    "                    view.depth[index] = depth;\n"
    "                    view.coverage[index] = 1;\n"
)
RASTER_WIN_REPLACEMENT = (
    RASTER_WIN_ANCHOR +
    "                    view.triangleId[index] = static_cast<std::uint32_t>(triangleIndex);\n"
)


def fail(msg):
    print(f"ABORT w82_gen_overlay: {msg}")
    return 2


def read_lf(path):
    return Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def require_once(text, anchor, name):
    count = text.count(anchor)
    if count != 1:
        raise ValueError(f"anchor {name} occurs {count} times (expected 1)")


def write_diff(text, out_text, src_path, out_path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8", newline="\n")
    diff = difflib.unified_diff(
        text.splitlines(keepends=True), out_text.splitlines(keepends=True),
        fromfile=str(src_path.as_posix()), tofile=out_path.as_posix(), n=3)
    diff_path = out_path.with_suffix(".diff")
    diff_text = "".join(diff)
    diff_path.write_text(diff_text, encoding="utf-8", newline="\n")
    hunks = sum(1 for line in diff_text.splitlines() if line.startswith("@@"))
    removed = [ln for ln in diff_text.splitlines(keepends=True)
               if ln.startswith("-") and not ln.startswith("---")]
    print(f"[w82_gen_overlay] wrote {out_path.as_posix()} diff_hunks={hunks} "
          f"removed_lines={len(removed)} prod_bytes={src_path.stat().st_size} "
          f"overlay_bytes={out_path.stat().st_size}")
    return removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default="src/geometry/bake.cpp")
    ap.add_argument("--raster", default="src/geometry/raster.cpp")
    ap.add_argument("--raster-h", default="src/geometry/raster.h")
    ap.add_argument("--bake-h", default="src/geometry/bake.h")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    bake_path, raster_path = Path(args.bake), Path(args.raster)
    raster_h_path, bake_h_path = Path(args.raster_h), Path(args.bake_h)
    for p in (bake_path, raster_path, raster_h_path, bake_h_path):
        if not p.is_file():
            return fail(f"production source not found: {p}")
    bake_text = read_lf(bake_path)
    raster_text = read_lf(raster_path)
    raster_h_text = read_lf(raster_h_path)
    bake_h_text = read_lf(bake_h_path)
    try:
        for name, anchor in (("insert_anchor", w79.ANCHOR_INSERT_BEFORE),
                             ("level_select", w79.OLD_LEVEL),
                             ("sample_call", w79.OLD_SAMPLE),
                             ("bake_texture_anchor", BAKE_TEXTURE_ANCHOR)):
            require_once(bake_text, anchor, name)
        for name, anchor in (("raster_init", RASTER_INIT_ANCHOR),
                             ("raster_win", RASTER_WIN_ANCHOR)):
            require_once(raster_text, anchor, name)
        require_once(raster_h_text, RASTER_H_ANCHOR, "raster_h_coverage")
        require_once(bake_h_text, BAKE_H_ANCHOR, "bake_h_depthmap")
    except ValueError as exc:
        return fail(str(exc))
    if "samplePlaneGuardedCatmullRom" in INSERT_CONN or "kPlaneTolRel" in INSERT_CONN:
        return fail("connectivity insert must not contain the frozen W81 plane guard")
    conn_fn_region = INSERT_CONN.split("sampleConnectivityGuardedCatmullRom", 1)[1]
    if "occlusionMarginRelative" in conn_fn_region:
        return fail("connectivity guard must not read the relative occlusion margin")

    # --- bake_conn.cpp: W79 anchors + CR insert + connectivity guard --------
    rc = w79.write_variant(bake_text, INSERT_CONN, NEW_SAMPLE_CONN,
                           "sampleConnectivityGuardedCatmullRom", bake_path,
                           outdir / "bake_conn.cpp")
    if rc != 0:
        return rc
    patched = (outdir / "bake_conn.cpp").read_text(encoding="utf-8")
    if BAKE_TEXTURE_ANCHOR not in patched:
        return fail("patched bake lost the bakeTexture anchor")
    # Insert the once-per-bake adjacency build (anchored, after validation).
    patched = patched.replace(BAKE_TEXTURE_ANCHOR, BAKE_TEXTURE_ANCHOR + BAKE_TEXTURE_INSERT, 1)
    stmt = "ConnAdjacency connAdjacency = buildConnectivityAdjacency(mesh);"
    if patched.count(stmt) != 1:
        return fail("connAdjacency build insertion failed")
    (outdir / "bake_conn.cpp").write_text(patched, encoding="utf-8", newline="\n")
    # Regenerate the diff so it describes the final overlay exactly.
    final_bake = patched
    diff = difflib.unified_diff(
        bake_text.splitlines(keepends=True), final_bake.splitlines(keepends=True),
        fromfile=str(bake_path.as_posix()),
        tofile=(outdir / "bake_conn.cpp").as_posix(), n=3)
    (outdir / "bake_conn.diff").write_text("".join(diff), encoding="utf-8", newline="\n")
    fn_region = patched.split("sampleConnectivityGuardedCatmullRom", 1)[1].split("choosePyramidLevel", 1)[0]
    if "occlusionMarginRelative" in fn_region:
        return fail("patched connectivity guard reads the relative occlusion margin")

    # --- raster_id.cpp: additive only ---------------------------------------
    raster_out = raster_text.replace(RASTER_INIT_ANCHOR, RASTER_INIT_REPLACEMENT, 1)
    raster_out = raster_out.replace(RASTER_WIN_ANCHOR, RASTER_WIN_REPLACEMENT, 1)
    removed = write_diff(raster_text, raster_out, raster_path, outdir / "raster_id.cpp")
    if removed:
        return fail(f"raster overlay removed {len(removed)} production lines (must be additive only)")

    # --- overlay headers -------------------------------------------------------
    include_dir = outdir / "include" / "geometry"
    include_dir.mkdir(parents=True, exist_ok=True)
    raster_h_out = raster_h_text.replace(RASTER_H_ANCHOR, RASTER_H_REPLACEMENT, 1)
    (include_dir / "raster.h").write_text(raster_h_out, encoding="utf-8", newline="\n")
    bake_h_out = bake_h_text.replace(BAKE_H_ANCHOR, BAKE_H_REPLACEMENT, 1)
    (include_dir / "bake.h").write_text(bake_h_out, encoding="utf-8", newline="\n")
    print(f"[w82_gen_overlay] wrote {(include_dir / 'raster.h').as_posix()} and "
          f"{(include_dir / 'bake.h').as_posix()}")
    print("[w82_gen_overlay] verified: raster additive-only; connectivity path "
          "contains no W79 margin and no W81 plane guard")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
