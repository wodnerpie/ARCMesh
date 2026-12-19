#!/usr/bin/env python3
"""W81 plane-overlay generator (evaluation only): derive the plane-guarded
Catmull-Rom bake overlay from the production src/geometry/bake.cpp by exact
anchored replacements, reusing the W79/W80 generator's anchors and its
Catmull-Rom insert by reference (tools/w79_gen_overlay.py, unchanged; imported,
never copied). Nothing in the repository is modified; the overlay and its
unified diff are written under the caller's (fresh W81) root.

The overlay changes ONLY level-0 source sampling: separable Catmull-Rom
(a = -0.5, the original W79/W80 kernel, unmodified) is used only when EVERY
tap of the 4x4 neighbourhood (x0-1..x0+2, y0-1..y0+2 around the clamped floor
cell) passes a local plane-consistency test against the source view's
production depth map (renderUntextured via View::finalise, carried in
BakeSourceView::depthMap):

  * the tap ray is the production unproject() ray through the integer tap
    pixel centre (exact production camera arithmetic, distortion included);
  * the predicted depth is that ray's intersection with the CURRENT
    geometric triangle plane (corners position0/1/2 of the triangle being
    baked, geometricNormal = cross(edge1, edge2) -- never the smoothed
    interpolated vertex normals), expressed as camera-z depth;
  * the tap is consistent when the stored production depth (float32 in
    RenderedView::depth, widened to double in SweepPixel) satisfies
        |tapDepth - predictedDepth| <= kPlaneTolRel * predictedDepth
    with kPlaneTolRel = 2^-12 (see Docs/07_validation/w81_preregistration.md
    for the derivation from float32 storage and the production
    camera/raster double arithmetic).

Any other level-0 read -- border neighbourhood, null depth map, camera-grid
mismatch, invalid/non-finite/non-positive tap depth, a degenerate triangle
plane, a ray (near-)parallel to the plane, a non-positive/non-finite
prediction, or any tap nearer/farther than the tolerance -- falls back to
exact production sampleBilinear. Levels >= 1 always use production bilinear.
No clamping of the reconstructed value is performed (overshoot preserved in
the float texture; the exporter's clamp01 is the only later clamp). No
analytic truth, alpha, masks or component ids enter the selection: only the
production depth map, the production camera, and the current triangle's
geometry, all already available inside bakeTexture.

Usage:
  python tools/w81_gen_overlay.py --bake src/geometry/bake.cpp \
      --out-plane D:/ARCMesh/W81-.../overlay/bake_plane.cpp
Exit: 0 wrote overlay + diff, 2 anchor mismatch (fail closed).
"""
import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w79_gen_overlay as w79  # noqa: E402  (unchanged; anchors + CR insert reused)

NEW_SAMPLE_PLANE = (
    "                    Vec3 colour;\n"
    "                    // W81 candidate overlay: plane-consistency-guarded\n"
    "                    // Catmull-Rom at level 0 only (every 4x4 tap's\n"
    "                    // production depth must match the depth predicted\n"
    "                    // by intersecting the tap ray with the current\n"
    "                    // geometric triangle plane within kPlaneTolRel);\n"
    "                    // exact production bilinear otherwise and at every\n"
    "                    // other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? samplePlaneGuardedCatmullRom(view, level.image, levelU,\n"
    "                                                           levelV, position0, position1,\n"
    "                                                           position2, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)

INSERT_PLANE = w79.INSERT_CR + r'''// W81 candidate guard (tools/w81_gen_overlay.py): local plane consistency.
//
// For every tap of the 4x4 neighbourhood the tap ray (production
// unproject() through the integer tap centre) is intersected with the
// CURRENT geometric triangle plane through position0/1/2 (the exact triangle
// being baked; its plane normal is cross(position1-position0,
// position2-position0), the same geometricNormal bakeTexture already computes
// for this slot -- never the smoothed interpolated vertex normals). The
// Catmull-Rom value is used only when every tap's production depth
// (frame.rasterDepthMap's SweepPixel seam: renderUntextured float32 depth
// widened to double by View::finalise) matches that predicted camera-z depth
// within the fixed relative tolerance below. The acceptance question is
// therefore "does this tap lie on this triangle's plane", not "is this tap
// within a percentage of the sample depth": a sloped coplanar surface passes
// at any slope, and a tap on a near-parallel foreign plate ~1% away fails.
//
// Tolerance derivation (fixed here, frozen in the W81 preregistration):
// kPlaneTolRel = 2^-12 = 4096 * 2^-24, i.e. 4096 float32 rounding units. The
// stored depth's only irreducible rounding is its float32 storage (relative
// error <= 2^-24). Every other production step is double: rasteriser
// screen/edge/inverse-z arithmetic (src/geometry/raster.cpp), production
// undistortNormalized (residual <= 1e-10 in normalised coordinates, i.e.
// ~1e-8 px), and this prediction (cross/dot products in double). Under the
// uncertainty gates below -- triangle sin(angle) >= 1e-3 and
// |cos(ray, plane normal)| >= 0.02, bounding the ray/plane conditioning --
// those double errors total well under 1e3 double ulps (~1e-13 relative),
// four orders below one float32 ulp. The 4096-unit budget is therefore a
// generous fixed safety factor over the float32 storage rounding, not a
// fixture distance: it sits ~40x below the ~1% camera-z step of a
// near-coplanar foreign plate at these depths while remaining far above any
// same-plane arithmetic mismatch. Uncertain predictions (degenerate plane,
// near-parallel ray, invalid undistortion, non-finite/non-positive
// prediction) fall back to bilinear, so the budget never has to cover
// ill-conditioned geometry.
constexpr double kPlaneTolRel = 1.0 / 4096.0;
constexpr double kPlaneMinSinTriangle = 1e-3;
constexpr double kPlaneMinRayCos = 0.02;

// Predicted camera-z depth of the tap ray through integer pixel (tapU, tapV)
// intersecting the plane through p0/p1/p2, or false when the prediction is
// uncertain (see above). The ray is production unproject() at depth 1, so its
// camera-space direction has z == 1 and the intersection parameter in that
// parametrisation IS the camera-z depth; the world intersection is formed
// explicitly and projected back through the production transform so the
// returned value is a camera-z depth by construction.
[[nodiscard]] bool planePredictedDepth(const Camera& camera, double tapU, double tapV,
                                      const Vec3& p0, const Vec3& p1, const Vec3& p2,
                                      double& depth)
{
    const Vec3 edge1 = p1 - p0;
    const Vec3 edge2 = p2 - p0;
    const Vec3 planeNormal = cross(edge1, edge2);
    const double edgeLengths = norm(edge1) * norm(edge2);
    const double normalLength = norm(planeNormal);
    if (!(edgeLengths > 0.0) || !(normalLength > 0.0) ||
        normalLength / edgeLengths < kPlaneMinSinTriangle) {
        return false;
    }
    if (!std::isfinite(tapU) || !std::isfinite(tapV)) {
        return false;
    }
    const UnprojectedPoint ray = unproject(camera, tapU, tapV, 1.0);
    if (!ray.valid) {
        return false;
    }
    const Vec3 origin = camera.worldToCamera.center();
    const Vec3 dirWorld = ray.world - origin;
    const double dirLength = norm(dirWorld);
    const double denominator = dot(planeNormal, dirWorld);
    if (!(dirLength > 0.0) || !(std::fabs(denominator) >=
                                kPlaneMinRayCos * normalLength * dirLength)) {
        return false;
    }
    const double t = dot(planeNormal, p0 - origin) / denominator;
    if (!std::isfinite(t) || !(t > 0.0)) {
        return false;
    }
    const Vec3 hit = camera.worldToCamera.apply(origin + dirWorld * t);
    if (!std::isfinite(hit.z) || !(hit.z > minimumCameraDepth)) {
        return false;
    }
    depth = hit.z;
    return true;
}

// W81 plane-guarded Catmull-Rom: used only when EVERY tap of the 4x4
// neighbourhood passes the plane test above. Any failure -- border, null
// depth map, camera-grid mismatch, invalid/bad tap depth, uncertain
// prediction, or a tap off the plane -- falls back to exact production
// sampleBilinear, so the guard can only turn a Catmull-Rom read into the
// production bilinear read.
[[nodiscard]] bool samplePlaneGuardedCatmullRom(const BakeSourceView& view,
                                                 const LinearImage& image, double u,
                                                 double v, const Vec3& planeP0,
                                                 const Vec3& planeP1, const Vec3& planeP2,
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
    if (view.depthMap == nullptr || view.camera.width != image.width ||
        view.camera.height != image.height) {
        return sampleBilinear(image, u, v, colour);
    }
    // The plane itself must be well posed before any tap is judged; a
    // degenerate current triangle falls back wholesale.
    double probeDepth = 0.0;
    if (!planePredictedDepth(view.camera, u, v, planeP0, planeP1, planeP2, probeDepth)) {
        return sampleBilinear(image, u, v, colour);
    }
    for (std::int64_t ty = y0 - 1; ty <= y0 + 2; ++ty) {
        for (std::int64_t tx = x0 - 1; tx <= x0 + 2; ++tx) {
            const SweepPixel& entry =
                view.depthMap[static_cast<std::size_t>(ty) * view.camera.width +
                              static_cast<std::size_t>(tx)];
            if (!entry.valid) {
                return sampleBilinear(image, u, v, colour);
            }
            const double tapDepth = entry.depth;
            if (!std::isfinite(tapDepth) || !(tapDepth > 0.0)) {
                return sampleBilinear(image, u, v, colour);
            }
            double predictedDepth = 0.0;
            if (!planePredictedDepth(view.camera, static_cast<double>(tx),
                                     static_cast<double>(ty), planeP0, planeP1, planeP2,
                                     predictedDepth)) {
                return sampleBilinear(image, u, v, colour);
            }
            if (std::fabs(tapDepth - predictedDepth) > kPlaneTolRel * predictedDepth) {
                return sampleBilinear(image, u, v, colour);
            }
        }
    }
    return sampleCatmullRom(image, u, v, colour);
}

'''


def fail(msg):
    print(f"ABORT w81_gen_overlay: {msg}")
    return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default="src/geometry/bake.cpp")
    ap.add_argument("--out-plane", required=True)
    args = ap.parse_args()
    src_path = Path(args.bake)
    if not src_path.is_file():
        return fail(f"production bake not found: {src_path}")
    raw = src_path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    for name, anchor in (("insert_anchor", w79.ANCHOR_INSERT_BEFORE),
                         ("level_select", w79.OLD_LEVEL), ("sample_call", w79.OLD_SAMPLE)):
        count = text.count(anchor)
        if count != 1:
            return fail(f"anchor {name} occurs {count} times (expected 1)")
    if "occlusionMarginRelative" in INSERT_PLANE:
        return fail("plane insert must not read the relative occlusion margin")
    out_path = Path(args.out_plane)
    rc = w79.write_variant(text, INSERT_PLANE, NEW_SAMPLE_PLANE,
                           "samplePlaneGuardedCatmullRom", src_path, out_path)
    if rc != 0:
        return rc
    # The plane overlay must not smuggle the 2% guard back in: the only
    # margin-relative reference in the patched sample region is the
    # production visibility test, which precedes sampling and is untouched.
    patched = out_path.read_text(encoding="utf-8")
    plane_fn = patched.split("samplePlaneGuardedCatmullRom", 1)[1].split("choosePyramidLevel", 1)[0]
    if "sampleGuardedCatmullRom" in patched or "occlusionMarginRelative" in plane_fn:
        return fail("plane overlay contains the W79 relative-depth guard")
    print("[w81_gen_overlay] plane overlay verified: no W79 guard symbols in plane path")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
