#!/usr/bin/env python3
"""W84 projected-footprint overlay generator (evaluation only): derive the
isolated footprint-guarded Catmull-Rom bake overlay from the production
src/geometry/bake.cpp by exact anchored replacements, reusing the W79
generator's anchors and Catmull-Rom insert by reference
(tools/w79_gen_overlay.py, unchanged; imported, never copied). Nothing in
the repository is modified; the overlay and its diff are written under the
caller's (fresh W84) root:

  <root>/overlay/bake_fp.cpp      footprint-guarded bake (+ .diff)

The guard (the single W84 candidate) uses the W79 separable Catmull-Rom
kernel (a = -0.5, verbatim insert) at level 0 only, and only when:

  * every tap of the 4x4 neighbourhood carries a valid, finite, positive
    entry in the source view's production depth map (no depth-margin
    comparison: the barrier test below replaces the W79 margin heuristic),
    and
  * no projected barrier segment intersects the 4x4 footprint rectangle
    (the union of the sixteen tap pixel areas, expanded by a frozen
    0.25 px safety margin).

Barrier edges are derived from the ACTUAL mesh and the actual source
camera (no labels, truth, alpha, masks or winner IDs enter the decision;
in particular the sampler does not read BakeSourceView::triangleIdMap):

  * static (view-independent): boundary edges (one incident triangle),
    non-manifold edges (three or more), edges incident to a degenerate
    triangle (sin of the corner angle < 1e-3), repeated-triangle edges,
    and sharp manifold edges whose two geometric unit normals turn by
    more than 30 degrees (dot < cos(30 deg));
  * view-dependent: manifold smooth edges whose two triangles are on
    opposite sides of the view horizon (facing signs differ or are zero:
    a silhouette edge), or whose projected signed areas have opposite
    signs or vanish (a fold/overlap edge in this view), or that cannot
    be projected at all.

Each barrier edge is clipped to the camera-space slab z >= 0.01, split
into subsegments of at most about one projected pixel by interpolating
in 3D and projecting every subpoint through the production camera
(distortion is therefore applied to the true projected curve, never
approximated by a chord between distorted endpoints), and inserted into
a per-view uniform pixel grid by the cell range of each subsegment's
axis-aligned bounding box. The grid is a CSR array built in two passes;
precomputation is bounded by O(edges log edges + views * (barrier
subsegments + grid cells + inserted entries)), with at most 1024
subsegments per edge: an edge whose visible projection exceeds that
budget, or whose visible portion cannot be projected finitely, marks
the whole view uncertain and every level-0 read in that view falls back
to exact production bilinear. There is NO graph-hop limit anywhere in
the guard (that was the rejected W82 mechanism): a tap many smooth
triangles away is accepted exactly when no barrier crosses the
footprint, and a tap one hop away is refused exactly when one does.

Any other failure -- border neighbourhood, null depth map, camera-grid
mismatch, invalid/bad tap depth, uncertain view, or a barrier crossing
-- falls back to exact production sampleBilinear. Levels >= 1 always
use production bilinear. The context (edges + per-view grids) is built
once per bakeTexture call from the mesh and the view cameras (the timed
preprocessing; its bytes are accounted in the probe).

Usage:
  python tools/w84_gen_overlay.py --bake src/geometry/bake.cpp \
      --outdir D:/ARCMesh/W84-.../overlay
Exit: 0 wrote overlay, 2 anchor mismatch (fail closed).
"""
import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w79_gen_overlay as w79  # noqa: E402  (unchanged; anchors + CR insert reused)

NEW_SAMPLE_FP = (
    "                    Vec3 colour;\n"
    "                    // W84 candidate overlay: projected-footprint-\n"
    "                    // guarded Catmull-Rom at level 0 only (every 4x4\n"
    "                    // tap valid in production depth AND no projected\n"
    "                    // barrier edge crossing the footprint rectangle);\n"
    "                    // exact production bilinear otherwise and at\n"
    "                    // every other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? sampleFootprintGuardedCatmullRom(\n"
    "                                  viewIndex, view, level.image, levelU,\n"
    "                                  levelV, fpContext, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)

BAKE_TEXTURE_ANCHOR = (
    "    if (texture.texelCount() == 0 || layout.triangles.empty()) {\n"
    "        return finish();\n"
    "    }\n"
)
BAKE_TEXTURE_INSERT = (
    "    // W84 candidate overlay: projected-footprint barrier grids for\n"
    "    // every bake view, built once per bake from the production mesh\n"
    "    // and cameras (counted in the paired bake timing as\n"
    "    // preprocessing).\n"
    "    FpContext fpContext = buildFootprintContextFromViews(mesh, views, viewCount);\n"
)

# The insert below is shared VERBATIM with tools/w84_probe.cpp (the probe
# imports this string split at the sampler marker); only the sampler at
# the end is overlay-only because it calls the bake-local kernels.
INSERT_FP_CORE = r'''// W84 candidate guard (tools/w84_gen_overlay.py): conservative
// screen-space barrier for the 4x4 level-0 footprint, derived from the
// actual mesh projected through the actual source camera. No graph-hop
// limit, no winner IDs, no labels/truth/alpha/masks: only the mesh
// triangles already in bakeTexture, the view cameras, and the
// production depth map's tap validity entries.
constexpr double kFpSharpDot = 0.8660254037844386; // cos(30 degrees)
constexpr double kFpMinSinTriangle = 1e-3;
constexpr double kFpRectMarginPx = 0.25;
constexpr double kFpClipZ = 0.01;
constexpr double kFpSubdivPx = 1.0;
constexpr std::size_t kFpMaxSubdiv = 1024;
constexpr std::uint8_t kFpEdgeStaticBarrier = 1;
constexpr std::uint8_t kFpEdgePair = 2;

struct FpEdge {
    std::uint32_t a = 0;
    std::uint32_t b = 0;
    std::int32_t t0 = -1;
    std::int32_t t1 = -1;
    std::uint8_t flags = 0;
    std::uint8_t pad[3] = {0, 0, 0};
};

struct FpGrid {
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::array<float, 4>> pieces; // x0,y0,x1,y1 barrier subsegments
    std::vector<std::uint32_t> cellOffsets;   // width*height + 1, CSR rows
    std::vector<std::uint32_t> cellEntries;   // piece indices per cell
    std::uint32_t barrierEdges = 0;
    std::uint32_t staticBarrierEdges = 0;
    std::uint32_t viewBarrierEdges = 0;
    std::uint32_t uncertainEdges = 0;
    bool uncertainGlobal = false;
};

struct FpContext {
    std::vector<FpEdge> edges;
    std::vector<FpGrid> grids; // one per camera, in caller order
    std::size_t edgeGroups = 0;
    std::size_t staticBarrierTotal = 0;
};

[[nodiscard]] std::vector<FpEdge> buildFootprintEdges(
    const Mesh& mesh, std::vector<Vec3>& unitNormals, std::vector<std::uint8_t>& usable)
{
    const std::size_t triCount = mesh.triangles.size();
    usable.assign(triCount, 0);
    unitNormals.assign(triCount, Vec3{});
    for (std::size_t t = 0; t < triCount; ++t) {
        const auto& tri = mesh.triangles[t];
        if (tri[0] >= mesh.vertices.size() || tri[1] >= mesh.vertices.size() ||
            tri[2] >= mesh.vertices.size()) {
            continue;
        }
        const Vec3 edge1 = mesh.vertices[tri[1]].position - mesh.vertices[tri[0]].position;
        const Vec3 edge2 = mesh.vertices[tri[2]].position - mesh.vertices[tri[0]].position;
        const Vec3 planeNormal = arcmesh::cross(edge1, edge2);
        const double edgeLengths = arcmesh::norm(edge1) * arcmesh::norm(edge2);
        const double normalLength = arcmesh::norm(planeNormal);
        if (!(edgeLengths > 0.0) || !(normalLength > 0.0) || !std::isfinite(normalLength) ||
            normalLength / edgeLengths < kFpMinSinTriangle) {
            continue;
        }
        usable[t] = 1;
        unitNormals[t] = planeNormal / normalLength;
    }
    struct EdgeEntry {
        std::uint32_t lo = 0;
        std::uint32_t hi = 0;
        std::uint32_t tri = 0;
    };
    std::vector<EdgeEntry> entries;
    entries.reserve(triCount * 3);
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
            entries.push_back({std::min(a, b), std::max(a, b),
                               static_cast<std::uint32_t>(t)});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const EdgeEntry& lhs, const EdgeEntry& rhs) {
        if (lhs.lo != rhs.lo) return lhs.lo < rhs.lo;
        if (lhs.hi != rhs.hi) return lhs.hi < rhs.hi;
        return lhs.tri < rhs.tri;
    });
    std::vector<FpEdge> edges;
    for (std::size_t begin = 0; begin < entries.size();) {
        std::size_t end = begin + 1;
        while (end < entries.size() && entries[end].lo == entries[begin].lo &&
               entries[end].hi == entries[begin].hi) {
            ++end;
        }
        FpEdge edge;
        edge.a = entries[begin].lo;
        edge.b = entries[begin].hi;
        const std::size_t count = end - begin;
        if (count == 2) {
            edge.t0 = static_cast<std::int32_t>(entries[begin].tri);
            edge.t1 = static_cast<std::int32_t>(entries[begin + 1].tri);
            edge.flags = static_cast<std::uint8_t>(edge.flags | kFpEdgePair);
            const bool distinct = edge.t0 != edge.t1;
            const bool bothUsable =
                distinct && usable[static_cast<std::size_t>(edge.t0)] != 0 &&
                usable[static_cast<std::size_t>(edge.t1)] != 0;
            if (!bothUsable) {
                edge.flags = static_cast<std::uint8_t>(edge.flags | kFpEdgeStaticBarrier);
            } else if (arcmesh::dot(unitNormals[static_cast<std::size_t>(edge.t0)],
                                    unitNormals[static_cast<std::size_t>(edge.t1)]) <
                       kFpSharpDot) {
                edge.flags = static_cast<std::uint8_t>(edge.flags | kFpEdgeStaticBarrier);
            }
        } else {
            // Boundary (1), non-manifold (>=3): static barrier.
            edge.t0 = static_cast<std::int32_t>(entries[begin].tri);
            edge.flags = static_cast<std::uint8_t>(edge.flags | kFpEdgeStaticBarrier);
        }
        edges.push_back(edge);
        begin = end;
    }
    return edges;
}

[[nodiscard]] bool footprintViewBarrier(const Mesh& mesh, const FpEdge& edge,
                                        const std::vector<Vec3>& unitNormals,
                                        const Camera& camera)
{
    // Only called for smooth manifold pairs (static barriers handled by
    // the caller). Silhouette: facing signs differ (or graze zero).
    // Fold: projected signed areas differ in sign (or vanish/unprojectable).
    const Vec3 center = camera.worldToCamera.center();
    double facing[2] = {0.0, 0.0};
    double area[2] = {0.0, 0.0};
    const std::int32_t tris[2] = {edge.t0, edge.t1};
    for (std::size_t k = 0; k < 2; ++k) {
        const auto& tri = mesh.triangles[static_cast<std::size_t>(tris[k])];
        Vec3 centroid{};
        for (std::size_t c = 0; c < 3; ++c) {
            centroid = centroid + mesh.vertices[tri[c]].position;
        }
        centroid = centroid * (1.0 / 3.0);
        const Vec3 toCamera = center - centroid;
        if (!(arcmesh::norm(toCamera) > 0.0)) {
            return true;
        }
        facing[k] = arcmesh::dot(unitNormals[static_cast<std::size_t>(tris[k])], toCamera);
        double px[3] = {0.0, 0.0, 0.0};
        double py[3] = {0.0, 0.0, 0.0};
        for (std::size_t c = 0; c < 3; ++c) {
            const auto pr = arcmesh::project(camera, mesh.vertices[tri[c]].position);
            if (!pr.valid) {
                return true;
            }
            px[c] = pr.u;
            py[c] = pr.v;
        }
        area[k] = 0.5 * ((px[1] - px[0]) * (py[2] - py[0]) -
                         (px[2] - px[0]) * (py[1] - py[0]));
    }
    if (facing[0] == 0.0 || facing[1] == 0.0 ||
        ((facing[0] > 0.0) != (facing[1] > 0.0))) {
        return true;
    }
    if (area[0] == 0.0 || area[1] == 0.0 || ((area[0] > 0.0) != (area[1] > 0.0))) {
        return true;
    }
    return false;
}

[[nodiscard]] bool segmentIntersectsRect(double x0, double y0, double x1, double y1,
                                         double minX, double minY, double maxX, double maxY)
{
    // Liang-Barsky clip test, inclusive bounds.
    const double dx = x1 - x0;
    const double dy = y1 - y0;
    double tEnter = 0.0;
    double tLeave = 1.0;
    const double p[4] = {-dx, dx, -dy, dy};
    const double q[4] = {x0 - minX, maxX - x0, y0 - minY, maxY - y0};
    for (std::size_t i = 0; i < 4; ++i) {
        if (p[i] == 0.0) {
            if (q[i] < 0.0) return false;
        } else {
            const double r = q[i] / p[i];
            if (p[i] < 0.0) {
                if (r > tLeave) return false;
                if (r > tEnter) tEnter = r;
            } else {
                if (r < tEnter) return false;
                if (r < tLeave) tLeave = r;
            }
        }
    }
    return tEnter <= tLeave;
}

[[nodiscard]] FpGrid buildFootprintGrid(const Mesh& mesh, const std::vector<FpEdge>& edges,
                                        const std::vector<Vec3>& unitNormals,
                                        const Camera& camera)
{
    FpGrid grid;
    grid.width = camera.width;
    grid.height = camera.height;
    const std::size_t cellCount =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    std::vector<std::uint32_t> counts(cellCount, 0);
    const auto cellLo = [](double v) {
        return static_cast<std::int64_t>(std::floor(v + 0.5));
    };
    for (const FpEdge& edge : edges) {
        const bool staticBarrier = (edge.flags & kFpEdgeStaticBarrier) != 0;
        bool barrier = staticBarrier;
        if (!barrier) {
            barrier = footprintViewBarrier(mesh, edge, unitNormals, camera);
        }
        if (!barrier) {
            continue;
        }
        ++grid.barrierEdges;
        if (staticBarrier) {
            ++grid.staticBarrierEdges;
        } else {
            ++grid.viewBarrierEdges;
        }
        const Vec3& wa = mesh.vertices[edge.a].position;
        const Vec3& wb = mesh.vertices[edge.b].position;
        const Vec3 ca = camera.worldToCamera.apply(wa);
        const Vec3 cb = camera.worldToCamera.apply(wb);
        if (!std::isfinite(ca.x) || !std::isfinite(ca.y) || !std::isfinite(ca.z) ||
            !std::isfinite(cb.x) || !std::isfinite(cb.y) || !std::isfinite(cb.z)) {
            grid.uncertainGlobal = true;
            ++grid.uncertainEdges;
            continue;
        }
        // Clip the 3D segment to the camera slab z >= kFpClipZ.
        double tLo = 0.0;
        double tHi = 1.0;
        bool visible = true;
        if (ca.z < kFpClipZ && cb.z < kFpClipZ) {
            visible = false;
        } else if (ca.z < kFpClipZ) {
            tLo = (kFpClipZ - ca.z) / (cb.z - ca.z);
        } else if (cb.z < kFpClipZ) {
            tHi = (kFpClipZ - cb.z) / (cb.z - ca.z);
        }
        if (!visible || !(tHi > tLo)) {
            continue;
        }
        const Vec3 pLo = wa + (wb - wa) * tLo;
        const Vec3 pHi = wa + (wb - wa) * tHi;
        const auto prLo = arcmesh::project(camera, pLo);
        const auto prHi = arcmesh::project(camera, pHi);
        if (!prLo.valid || !prHi.valid) {
            grid.uncertainGlobal = true;
            ++grid.uncertainEdges;
            continue;
        }
        const double length = std::hypot(prHi.u - prLo.u, prHi.v - prLo.v);
        if (!std::isfinite(length) || length > kFpSubdivPx * static_cast<double>(kFpMaxSubdiv)) {
            grid.uncertainGlobal = true;
            ++grid.uncertainEdges;
            continue;
        }
        const std::size_t subdiv =
            std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(length / kFpSubdivPx)));
        std::vector<std::array<double, 2>> pts;
        pts.reserve(subdiv + 1);
        bool ok = true;
        for (std::size_t i = 0; i <= subdiv; ++i) {
            const double t = static_cast<double>(i) / static_cast<double>(subdiv);
            const Vec3 p = pLo + (pHi - pLo) * t;
            const auto pr = arcmesh::project(camera, p);
            if (!pr.valid) {
                ok = false;
                break;
            }
            pts.push_back({pr.u, pr.v});
        }
        if (!ok) {
            grid.uncertainGlobal = true;
            ++grid.uncertainEdges;
            continue;
        }
        for (std::size_t i = 0; i + 1 < pts.size(); ++i) {
            // Cell ranges are computed from the stored float32 piece
            // coordinates in both passes, so the CSR reservation and the
            // fill below can never disagree at a cell boundary.
            const float fx0 = static_cast<float>(pts[i][0]);
            const float fy0 = static_cast<float>(pts[i][1]);
            const float fx1 = static_cast<float>(pts[i + 1][0]);
            const float fy1 = static_cast<float>(pts[i + 1][1]);
            const std::int64_t cx0 = cellLo(std::min(fx0, fx1));
            const std::int64_t cx1 = cellLo(std::max(fx0, fx1));
            const std::int64_t cy0 = cellLo(std::min(fy0, fy1));
            const std::int64_t cy1 = cellLo(std::max(fy0, fy1));
            const std::int64_t gx0 = std::max<std::int64_t>(cx0, 0);
            const std::int64_t gx1 =
                std::min<std::int64_t>(cx1, static_cast<std::int64_t>(grid.width) - 1);
            const std::int64_t gy0 = std::max<std::int64_t>(cy0, 0);
            const std::int64_t gy1 =
                std::min<std::int64_t>(cy1, static_cast<std::int64_t>(grid.height) - 1);
            if (gx0 > gx1 || gy0 > gy1) {
                continue;
            }
            grid.pieces.push_back({fx0, fy0, fx1, fy1});
            for (std::int64_t cy = gy0; cy <= gy1; ++cy) {
                for (std::int64_t cx = gx0; cx <= gx1; ++cx) {
                    ++counts[static_cast<std::size_t>(cy) * grid.width +
                             static_cast<std::size_t>(cx)];
                }
            }
        }
    }
    grid.cellOffsets.assign(cellCount + 1, 0);
    for (std::size_t i = 0; i < cellCount; ++i) {
        grid.cellOffsets[i + 1] = grid.cellOffsets[i] + counts[i];
    }
    grid.cellEntries.assign(grid.cellOffsets[cellCount], 0);
    std::vector<std::uint32_t> cursor(grid.cellOffsets.begin(), grid.cellOffsets.end() - 1);
    // Second pass over pieces is avoided by re-deriving cell ranges in
    // piece order; counts above already reserved the slots in order.
    for (std::uint32_t pieceIndex = 0; pieceIndex < grid.pieces.size(); ++pieceIndex) {
        const auto& piece = grid.pieces[pieceIndex];
        const std::int64_t cx0 = cellLo(std::min(piece[0], piece[2]));
        const std::int64_t cx1 = cellLo(std::max(piece[0], piece[2]));
        const std::int64_t cy0 = cellLo(std::min(piece[1], piece[3]));
        const std::int64_t cy1 = cellLo(std::max(piece[1], piece[3]));
        const std::int64_t gx0 = std::max<std::int64_t>(cx0, 0);
        const std::int64_t gx1 =
            std::min<std::int64_t>(cx1, static_cast<std::int64_t>(grid.width) - 1);
        const std::int64_t gy0 = std::max<std::int64_t>(cy0, 0);
        const std::int64_t gy1 =
            std::min<std::int64_t>(cy1, static_cast<std::int64_t>(grid.height) - 1);
        for (std::int64_t cy = gy0; cy <= gy1; ++cy) {
            for (std::int64_t cx = gx0; cx <= gx1; ++cx) {
                const std::size_t cell = static_cast<std::size_t>(cy) * grid.width +
                                         static_cast<std::size_t>(cx);
                grid.cellEntries[cursor[cell]++] = pieceIndex;
            }
        }
    }
    return grid;
}

[[nodiscard]] FpContext buildFootprintContext(const Mesh& mesh, const Camera* cameras,
                                              std::size_t cameraCount)
{
    FpContext context;
    std::vector<Vec3> unitNormals;
    std::vector<std::uint8_t> usable;
    context.edges = buildFootprintEdges(mesh, unitNormals, usable);
    context.edgeGroups = context.edges.size();
    for (const FpEdge& edge : context.edges) {
        if ((edge.flags & kFpEdgeStaticBarrier) != 0) {
            ++context.staticBarrierTotal;
        }
    }
    context.grids.reserve(cameraCount);
    for (std::size_t i = 0; i < cameraCount; ++i) {
        context.grids.push_back(
            buildFootprintGrid(mesh, context.edges, unitNormals, cameras[i]));
    }
    return context;
}

enum class FpCat : std::uint8_t {
    NotL0 = 0,
    Accept = 1,
    Border = 2,
    NoDepth = 3,
    TapInvalid = 4,
    TapBadDepth = 5,
    Barrier = 6,
    Uncertain = 7,
    FpInput = 8,
};

[[nodiscard]] FpCat footprintCategory(double u, double v, const SweepPixel* depthMap,
                                      std::uint32_t camW, std::uint32_t camH,
                                      std::size_t viewIndex, const FpContext& context)
{
    constexpr double kEps = 1e-4;
    if (camW == 0 || camH == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        return FpCat::FpInput;
    }
    const double maxX = static_cast<double>(camW) - 1.0;
    const double maxY = static_cast<double>(camH) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) {
        return FpCat::FpInput;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    const auto x0 = static_cast<std::int64_t>(std::floor(u));
    const auto y0 = static_cast<std::int64_t>(std::floor(v));
    if (x0 < 1 || y0 < 1 || x0 + 2 > static_cast<std::int64_t>(camW) - 1 ||
        y0 + 2 > static_cast<std::int64_t>(camH) - 1) {
        return FpCat::Border;
    }
    if (depthMap == nullptr || viewIndex >= context.grids.size()) {
        return FpCat::NoDepth;
    }
    const FpGrid& grid = context.grids[viewIndex];
    if (grid.width != camW || grid.height != camH) {
        return FpCat::FpInput;
    }
    if (grid.uncertainGlobal) {
        return FpCat::Uncertain;
    }
    for (std::int64_t ty = y0 - 1; ty <= y0 + 2; ++ty) {
        for (std::int64_t tx = x0 - 1; tx <= x0 + 2; ++tx) {
            const SweepPixel& entry =
                depthMap[static_cast<std::size_t>(ty) * camW + static_cast<std::size_t>(tx)];
            if (!entry.valid) {
                return FpCat::TapInvalid;
            }
            const double tapDepth = entry.depth;
            if (!std::isfinite(tapDepth) || !(tapDepth > 0.0)) {
                return FpCat::TapBadDepth;
            }
        }
    }
    const double minX = static_cast<double>(x0) - 1.5 - kFpRectMarginPx;
    const double maxXr = static_cast<double>(x0) + 2.5 + kFpRectMarginPx;
    const double minY = static_cast<double>(y0) - 1.5 - kFpRectMarginPx;
    const double maxYr = static_cast<double>(y0) + 2.5 + kFpRectMarginPx;
    const auto cellOf = [](double c) {
        return static_cast<std::int64_t>(std::floor(c + 0.5));
    };
    const std::int64_t cx0 = std::max<std::int64_t>(cellOf(minX), 0);
    const std::int64_t cx1 =
        std::min<std::int64_t>(cellOf(maxXr), static_cast<std::int64_t>(camW) - 1);
    const std::int64_t cy0 = std::max<std::int64_t>(cellOf(minY), 0);
    const std::int64_t cy1 =
        std::min<std::int64_t>(cellOf(maxYr), static_cast<std::int64_t>(camH) - 1);
    for (std::int64_t cy = cy0; cy <= cy1; ++cy) {
        for (std::int64_t cx = cx0; cx <= cx1; ++cx) {
            const std::size_t cell =
                static_cast<std::size_t>(cy) * camW + static_cast<std::size_t>(cx);
            if (cell >= grid.cellOffsets.size()) {
                return FpCat::Uncertain;
            }
            for (std::uint32_t slot = grid.cellOffsets[cell];
                 slot < grid.cellOffsets[cell + 1]; ++slot) {
                const std::uint32_t pieceIndex = grid.cellEntries[slot];
                if (pieceIndex >= grid.pieces.size()) {
                    return FpCat::Uncertain;
                }
                const auto& piece = grid.pieces[pieceIndex];
                if (segmentIntersectsRect(piece[0], piece[1], piece[2], piece[3],
                                          minX, minY, maxXr, maxYr)) {
                    return FpCat::Barrier;
                }
            }
        }
    }
    return FpCat::Accept;
}

'''

INSERT_FP_SAMPLER = r'''// W84 overlay sampler (tools/w84_gen_overlay.py): W79 Catmull-Rom only
// when footprintCategory accepts; exact production bilinear for every
// other level-0 read. The decision reads only the production depth
// map's tap validity and the precomputed barrier grids (mesh + cameras);
// it does not read triangleIdMap, alpha, masks or any label.
[[nodiscard]] bool sampleFootprintGuardedCatmullRom(std::size_t viewIndex,
                                                    const BakeSourceView& view,
                                                    const LinearImage& image, double u,
                                                    double v, const FpContext& context,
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
    const FpCat cat = footprintCategory(u, v, view.depthMap, view.camera.width,
                                        view.camera.height, viewIndex, context);
    if (cat == FpCat::Accept && view.camera.width == image.width &&
        view.camera.height == image.height) {
        return sampleCatmullRom(image, u, v, colour);
    }
    return sampleBilinear(image, u, v, colour);
}

[[nodiscard]] FpContext buildFootprintContextFromViews(const Mesh& mesh,
                                                       const BakeSourceView* views,
                                                       std::size_t viewCount)
{
    std::vector<Camera> cameras;
    cameras.reserve(viewCount);
    for (std::size_t i = 0; i < viewCount; ++i) {
        cameras.push_back(views[i].camera);
    }
    return buildFootprintContext(mesh, cameras.data(), cameras.size());
}

'''

INSERT_FP = w79.INSERT_CR + INSERT_FP_CORE + INSERT_FP_SAMPLER


def fail(msg):
    print(f"ABORT w84_gen_overlay: {msg}")
    return 2


def read_lf(path):
    return Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def require_once(text, anchor, name):
    count = text.count(anchor)
    if count != 1:
        raise ValueError(f"anchor {name} occurs {count} times (expected 1)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default="src/geometry/bake.cpp")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    bake_path = Path(args.bake)
    if not bake_path.is_file():
        return fail(f"production source not found: {bake_path}")
    bake_text = read_lf(bake_path)
    try:
        for name, anchor in (("insert_anchor", w79.ANCHOR_INSERT_BEFORE),
                             ("level_select", w79.OLD_LEVEL),
                             ("sample_call", w79.OLD_SAMPLE),
                             ("bake_texture_anchor", BAKE_TEXTURE_ANCHOR)):
            require_once(bake_text, anchor, name)
    except ValueError as exc:
        return fail(str(exc))
    if "triangleIdMap" in INSERT_FP_CORE:
        return fail("footprint core must not read winner IDs (triangleIdMap)")
    if "kConnMaxHops" in INSERT_FP or "connLocallyLinked" in INSERT_FP:
        return fail("footprint guard must not contain the frozen W82 hop walk")
    if "occlusionMarginRelative" in INSERT_FP:
        return fail("footprint guard must not read the W79 depth margin")
    rc = w79.write_variant(bake_text, INSERT_FP, NEW_SAMPLE_FP,
                           "sampleFootprintGuardedCatmullRom", bake_path,
                           outdir / "bake_fp.cpp")
    if rc != 0:
        return rc
    patched = (outdir / "bake_fp.cpp").read_text(encoding="utf-8")
    if BAKE_TEXTURE_ANCHOR not in patched:
        return fail("patched bake lost the bakeTexture anchor")
    patched = patched.replace(BAKE_TEXTURE_ANCHOR, BAKE_TEXTURE_ANCHOR + BAKE_TEXTURE_INSERT, 1)
    stmt = "FpContext fpContext = buildFootprintContextFromViews(mesh, views, viewCount);"
    if patched.count(stmt) != 1:
        return fail("fpContext build insertion failed")
    (outdir / "bake_fp.cpp").write_text(patched, encoding="utf-8", newline="\n")
    final_bake = patched
    diff = difflib.unified_diff(
        bake_text.splitlines(keepends=True), final_bake.splitlines(keepends=True),
        fromfile=str(bake_path.as_posix()),
        tofile=(outdir / "bake_fp.cpp").as_posix(), n=3)
    diff_text = "".join(diff)
    (outdir / "bake_fp.diff").write_text(diff_text, encoding="utf-8", newline="\n")
    fn_region = patched.split("sampleFootprintGuardedCatmullRom", 1)[1].split(
        "choosePyramidLevel", 1)[0]
    if "triangleIdMap" in fn_region:
        return fail("patched footprint sampler reads triangleIdMap")
    if "occlusionMarginRelative" in fn_region:
        return fail("patched footprint sampler reads the relative occlusion margin")
    print(f"[w84_gen_overlay] wrote {(outdir / 'bake_fp.cpp').as_posix()} "
          f"diff_hunks={sum(1 for ln in diff_text.splitlines() if ln.startswith('@@'))}")
    print("[w84_gen_overlay] verified: no winner IDs, no hop walk, no depth margin "
          "in the footprint guard; level-0 only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
