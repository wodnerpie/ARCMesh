#!/usr/bin/env python3
"""W87 renormalized-bilinear overlay generator (evaluation only): derive
the isolated renormalized level-0 bilinear bake overlay from the
production src/geometry/bake.cpp by exact anchored replacements, reusing
the W79 generator's anchors by reference (tools/w79_gen_overlay.py,
unchanged; imported, never copied). Nothing in the repository is
modified; the overlay and its diff are written under the caller's
(fresh W87) root:

  <root>/overlay/bake_renorm.cpp      renormalized-bilinear bake (+ .diff)

The single W87 candidate (support-policy change, W85 PARK successor):
at level 0 only, renormalize the ORIGINAL positive production bilinear
weights over the taps [ (x0,y0), (x1,y0), (x0,y1), (x1,y1) ] whose
production depth-map entry (BakeSourceView::depthMap, the
renderUntextured seam via View::finalise) is valid, finite and positive,
but ONLY where support is partial: at least one positive-weight tap is
valid/finite/positive and at least one positive-weight tap is not.

Exact production sampleBilinear is used unchanged whenever:
  * every positive-weight tap is valid (all-valid active 2x2 support,
    regardless of zero-weight or outer 4x4 taps),
  * no positive-weight tap is valid (zero remaining support),
  * the depth map is null (missing depth),
  * the camera grid does not match the level-0 image grid
    (mismatched dimensions),
  * the sample is out of domain / non-finite (bilinear fails, as before),
  * the pyramid level is > 0 (levels >= 1 always use sampleBilinear).
No cubic kernel, no view-selection change, no alpha/truth/labels, no
winner IDs and no occlusion-margin comparison enter the decision: only
the four bilinear taps' own depth entries and their original weights.

Usage:
  python tools/w87_gen_overlay.py --bake src/geometry/bake.cpp \
      --outdir D:/ARCMesh/W87-.../overlay
Exit: 0 wrote overlay, 2 anchor mismatch (fail closed).
"""
import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w79_gen_overlay as w79  # noqa: E402  (unchanged; anchors reused)

INSERT_RENORM = r'''// W87 candidate overlay (tools/w87_gen_overlay.py): renormalized
// level-0 bilinear over finite positive valid production-depth taps,
// partial positive-weight support only; exact production bilinear
// otherwise and at every level > 0. The decision reads only the four
// bilinear taps' own BakeSourceView::depthMap entries (renderUntextured
// seam) and the original bilinear weights; no alpha, labels, truth,
// winner IDs or occlusion margin enter it.
[[nodiscard]] bool sampleRenormalizedBilinear(const BakeSourceView& view,
                                              const LinearImage& image, double u,
                                              double v, Vec3& colour)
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
    if (view.depthMap == nullptr || view.camera.width != image.width ||
        view.camera.height != image.height) {
        return sampleBilinear(image, u, v, colour);
    }
    const auto x0 = static_cast<std::uint32_t>(std::floor(u));
    const auto y0 = static_cast<std::uint32_t>(std::floor(v));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const std::uint32_t tapX[4] = {x0, x1, x0, x1};
    const std::uint32_t tapY[4] = {y0, y0, y1, y1};
    const double tapW[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                            (1.0 - fx) * fy, fx * fy};
    const float* tapP[4] = {image.pixel(x0, y0), image.pixel(x1, y0),
                            image.pixel(x0, y1), image.pixel(x1, y1)};
    bool anyPositiveValid = false;
    bool anyPositiveInvalid = false;
    double validWeightSum = 0.0;
    for (std::size_t tap = 0; tap < 4; ++tap) {
        if (!(tapW[tap] > 0.0)) {
            continue;
        }
        const SweepPixel& entry =
            view.depthMap[static_cast<std::size_t>(tapY[tap]) * view.camera.width +
                          static_cast<std::size_t>(tapX[tap])];
        const bool validTap = entry.valid && std::isfinite(entry.depth) && entry.depth > 0.0;
        if (validTap) {
            anyPositiveValid = true;
            validWeightSum += tapW[tap];
        } else {
            anyPositiveInvalid = true;
        }
    }
    if (!anyPositiveValid || !anyPositiveInvalid || !(validWeightSum > 0.0)) {
        return sampleBilinear(image, u, v, colour);
    }
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (std::size_t tap = 0; tap < 4; ++tap) {
        if (!(tapW[tap] > 0.0)) {
            continue;
        }
        const SweepPixel& entry =
            view.depthMap[static_cast<std::size_t>(tapY[tap]) * view.camera.width +
                          static_cast<std::size_t>(tapX[tap])];
        if (!entry.valid || !std::isfinite(entry.depth) || !(entry.depth > 0.0)) {
            continue;
        }
        sum0 += tapW[tap] * static_cast<double>(tapP[tap][0]);
        sum1 += tapW[tap] * static_cast<double>(tapP[tap][1]);
        sum2 += tapW[tap] * static_cast<double>(tapP[tap][2]);
    }
    colour = Vec3{sum0 / validWeightSum, sum1 / validWeightSum, sum2 / validWeightSum};
    return true;
}

'''

NEW_SAMPLE_RENORM = (
    "                    Vec3 colour;\n"
    "                    // W87 candidate overlay: renormalized bilinear\n"
    "                    // at level 0 only (partial positive-weight\n"
    "                    // depth-valid support); exact production\n"
    "                    // bilinear otherwise and at every other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? sampleRenormalizedBilinear(view, level.image,\n"
    "                                                       levelU, levelV, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)


def fail(msg):
    print(f"ABORT w87_gen_overlay: {msg}")
    return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default="src/geometry/bake.cpp")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    outdir = Path(args.outdir)
    bake_path = Path(args.bake)
    if not bake_path.is_file():
        return fail(f"production source not found: {bake_path}")
    raw = bake_path.read_bytes()
    bake_text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    for name, anchor in (("insert_anchor", w79.ANCHOR_INSERT_BEFORE),
                         ("level_select", w79.OLD_LEVEL),
                         ("sample_call", w79.OLD_SAMPLE)):
        count = bake_text.count(anchor)
        if count != 1:
            return fail(f"anchor {name} occurs {count} times (expected 1)")
    if "triangleIdMap" in INSERT_RENORM:
        return fail("renorm insert must not read winner IDs (triangleIdMap)")
    if "sampleCatmullRom" in INSERT_RENORM or "CatmullRom" in INSERT_RENORM:
        return fail("renorm insert must not contain a cubic kernel")
    if "occlusionMarginRelative" in INSERT_RENORM:
        return fail("renorm insert must not read the occlusion margin")
    rc = w79.write_variant(bake_text, INSERT_RENORM, NEW_SAMPLE_RENORM,
                           "sampleRenormalizedBilinear", bake_path,
                           outdir / "bake_renorm.cpp")
    if rc != 0:
        return rc
    patched = (outdir / "bake_renorm.cpp").read_text(encoding="utf-8")
    fn_region = patched.split("sampleRenormalizedBilinear", 1)[1].split(
        "choosePyramidLevel", 1)[0]
    if "triangleIdMap" in fn_region:
        return fail("patched renorm sampler reads triangleIdMap")
    if "CatmullRom" in fn_region:
        return fail("patched renorm sampler contains a cubic kernel")
    print(f"[w87_gen_overlay] wrote {(outdir / 'bake_renorm.cpp').as_posix()}")
    print("[w87_gen_overlay] verified: partial positive-weight level-0 "
          "renormalized bilinear only; exact bilinear otherwise / L>0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
