#!/usr/bin/env python3
"""W79 overlay generator (evaluation only): derive the two isolated bake
overlays from the production src/geometry/bake.cpp by exact anchored
replacements. Nothing in the repository is modified; the overlays and their
unified diffs are written under the caller's (fresh W79) root.

Both overlays change ONLY level-0 source sampling:
  * bake_cr.cpp    -- unconditional separable Catmull-Rom 4x4 (the W78 kernel,
                      bilinear border fallback), and
  * bake_guard.cpp -- the same Catmull-Rom only when every tap of the 4x4
                      neighbourhood has a finite, positive, valid entry in
                      the source view's production depth map (renderUntextured
                      via View::finalise) whose camera-z depth is consistent
                      with the projected sample depth within the production
                      relative occlusion margin
                      (BakeOptions::occlusionMarginRelative, two-sided:
                      |tapDepth - projectedDepth| <= margin * projectedDepth).
                      Every other level-0 read -- no depth map, any invalid /
                      non-finite / non-positive tap, any tap nearer or farther
                      than the margin, or a neighbourhood leaving the image --
                      falls back to exact production sampleBilinear. Levels
                      >= 1 always use production sampleBilinear.
No clamping of the reconstructed value is performed (overshoot preserved in
the float texture; the exporter's clamp01 is the only later clamp).

Usage:
  python tools/w79_gen_overlay.py --bake src/geometry/bake.cpp \
      --out-cr D:/ARCMesh/W79-.../overlay/bake_cr.cpp \
      --out-guard D:/ARCMesh/W79-.../overlay/bake_guard.cpp
Exit: 0 wrote overlays + diffs, 2 anchor mismatch (fail closed).
"""
import argparse
import difflib
import sys
from pathlib import Path

ANCHOR_INSERT_BEFORE = (
    "// The level whose scale factor is closest to the texel footprint in a log"
)

OLD_LEVEL = (
    "                    const auto& level = view.pyramid->levels[choosePyramidLevel(\n"
    "                        *view.pyramid, footprint)];"
)
NEW_LEVEL = (
    "                    const std::size_t levelIndex = choosePyramidLevel(\n"
    "                        *view.pyramid, footprint);\n"
    "                    const auto& level = view.pyramid->levels[levelIndex];"
)

OLD_SAMPLE = (
    "                    Vec3 colour;\n"
    "                    if (!sampleBilinear(level.image, levelU, levelV, colour)) {"
)
NEW_SAMPLE_CR = (
    "                    Vec3 colour;\n"
    "                    // W79 overlay (control): unconditional separable\n"
    "                    // Catmull-Rom at level 0 only; production bilinear\n"
    "                    // at every other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? sampleCatmullRom(level.image, levelU, levelV, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)
NEW_SAMPLE_GUARD = (
    "                    Vec3 colour;\n"
    "                    // W79 candidate overlay: depth-guarded Catmull-Rom\n"
    "                    // at level 0 only (every 4x4 tap must carry finite\n"
    "                    // positive valid production depth consistent with\n"
    "                    // the projected sample within the production\n"
    "                    // relative occlusion margin); exact production\n"
    "                    // bilinear otherwise and at every other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? sampleGuardedCatmullRom(view, level.image, levelU, levelV,\n"
    "                                                      evaluation.projected.depth,\n"
    "                                                      options.occlusionMarginRelative, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)

INSERT_CR = r'''// W79 generated overlay (tools/w79_gen_overlay.py): separable Catmull-Rom
// 4x4 reconstruction with the Catmull-Rom kernel (a = -0.5); the W78 control
// kernel. Domain and clamping rules are identical to sampleBilinear. When
// the full 4x4 neighbourhood (x0-1 .. x0+2, y0-1 .. y0+2 around the floor
// cell) lies inside the image the bicubic value is returned UNCLAMPED: it may
// overshoot the neighbourhood range or leave [0, 1], and that overshoot is
// preserved in the float texture (the exporter's clamp01 in linearToSrgb8 is
// the only later clamp). Near any border the sampler falls back to
// sampleBilinear, so the level-0 kernel is Catmull-Rom in the interior and
// bilinear within one pixel of the edge.
[[nodiscard]] bool sampleCatmullRom(const LinearImage& image, double u, double v, Vec3& colour)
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
    const double fx = u - static_cast<double>(x0);
    const double fy = v - static_cast<double>(y0);
    const auto cubic = [](double t, double p0, double p1, double p2, double p3) {
        const double t2 = t * t;
        const double t3 = t2 * t;
        return p0 * (-0.5 * t3 + t2 - 0.5 * t) + p1 * (1.5 * t3 - 2.5 * t2 + 1.0) +
               p2 * (-1.5 * t3 + 2.0 * t2 + 0.5 * t) + p3 * (0.5 * t3 - 0.5 * t2);
    };
    double rows[4][3] = {};
    for (std::size_t row = 0; row < 4; ++row) {
        const auto yy = static_cast<std::uint32_t>(y0 - 1) + static_cast<std::uint32_t>(row);
        const float* p0 = image.pixel(static_cast<std::uint32_t>(x0 - 1), yy);
        const float* p1 = image.pixel(static_cast<std::uint32_t>(x0), yy);
        const float* p2 = image.pixel(static_cast<std::uint32_t>(x0 + 1), yy);
        const float* p3 = image.pixel(static_cast<std::uint32_t>(x0 + 2), yy);
        for (std::size_t channel = 0; channel < 3; ++channel) {
            rows[row][channel] = cubic(fx, p0[channel], p1[channel], p2[channel], p3[channel]);
        }
    }
    for (std::size_t channel = 0; channel < 3; ++channel) {
        const double value = cubic(fy, rows[0][channel], rows[1][channel], rows[2][channel],
                                   rows[3][channel]);
        if (channel == 0) {
            colour.x = value;
        } else if (channel == 1) {
            colour.y = value;
        } else {
            colour.z = value;
        }
    }
    return true;
}

'''

INSERT_GUARD = INSERT_CR + r'''// W79 candidate guard (tools/w79_gen_overlay.py): the Catmull-Rom value is
// used only when EVERY tap of the 4x4 neighbourhood (the same x0-1 .. x0+2 /
// y0-1 .. y0+2 integer taps sampleCatmullRom would read) has an entry in the
// source view's production depth map -- frame.rasterDepthMap's SweepPixel
// seam (renderUntextured -> View::finalise), never analytic depth, alpha,
// masks, component ids or truth -- that is valid, finite, positive, and
// consistent with the projected sample depth:
//     |tapDepth - projectedDepth| <= marginRelative * projectedDepth
// with marginRelative = BakeOptions::occlusionMarginRelative (the existing
// production relative occlusion margin, 0.02 by default), applied two-sided
// so a tap on a farther surface behind the sample (a covered background step)
// rejects exactly like a tap on a nearer occluder. Any failure -- a 4x4
// neighbourhood leaving the image, a null depth map, a camera grid that does
// not match the level-0 image grid, a non-finite/non-positive projected depth
// or margin, or the first inconsistent tap in row-major order -- falls back
// to exact production sampleBilinear, so the guard can only ever turn a
// Catmull-Rom read into the production bilinear read.
[[nodiscard]] bool sampleGuardedCatmullRom(const BakeSourceView& view, const LinearImage& image,
                                           double u, double v, double projectedDepth,
                                           double marginRelative, Vec3& colour)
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
        view.camera.height != image.height || !std::isfinite(projectedDepth) ||
        !(projectedDepth > 0.0) || !std::isfinite(marginRelative) || marginRelative < 0.0) {
        return sampleBilinear(image, u, v, colour);
    }
    const double tolerance = marginRelative * projectedDepth;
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
            if (std::fabs(tapDepth - projectedDepth) > tolerance) {
                return sampleBilinear(image, u, v, colour);
            }
        }
    }
    return sampleCatmullRom(image, u, v, colour);
}

'''


def fail(msg):
    print(f"ABORT w79_gen_overlay: {msg}")
    return 2


def build(text, insert, new_sample):
    out_text = text.replace(ANCHOR_INSERT_BEFORE, insert + ANCHOR_INSERT_BEFORE, 1)
    out_text = out_text.replace(OLD_LEVEL, NEW_LEVEL, 1)
    out_text = out_text.replace(OLD_SAMPLE, new_sample, 1)
    return out_text


def write_variant(text, insert, new_sample, symbol, src_path, out_path):
    out_text = build(text, insert, new_sample)
    if symbol not in out_text or "levelIndex == 0" not in out_text:
        return fail(f"patched text missing expected symbols for {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8", newline="\n")
    diff = difflib.unified_diff(
        text.splitlines(keepends=True), out_text.splitlines(keepends=True),
        fromfile=str(src_path.as_posix()), tofile=out_path.as_posix(), n=3)
    diff_path = out_path.with_suffix(".diff")
    diff_path.write_text("".join(diff), encoding="utf-8", newline="\n")
    hunks = sum(1 for line in diff_path.read_text(encoding="utf-8").splitlines()
                if line.startswith("@@"))
    print(f"[w79_gen_overlay] wrote {out_path.as_posix()} diff_hunks={hunks} "
          f"prod_bytes={src_path.stat().st_size} overlay_bytes={out_path.stat().st_size}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default="src/geometry/bake.cpp")
    ap.add_argument("--out-cr", required=True)
    ap.add_argument("--out-guard", required=True)
    args = ap.parse_args()
    src_path = Path(args.bake)
    if not src_path.is_file():
        return fail(f"production bake not found: {src_path}")
    raw = src_path.read_bytes()
    text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    for name, anchor in (("insert_anchor", ANCHOR_INSERT_BEFORE),
                         ("level_select", OLD_LEVEL), ("sample_call", OLD_SAMPLE)):
        count = text.count(anchor)
        if count != 1:
            return fail(f"anchor {name} occurs {count} times (expected 1)")
    rc = write_variant(text, INSERT_CR, NEW_SAMPLE_CR, "sampleCatmullRom",
                       src_path, Path(args.out_cr))
    if rc != 0:
        return rc
    return write_variant(text, INSERT_GUARD, NEW_SAMPLE_GUARD, "sampleGuardedCatmullRom",
                         src_path, Path(args.out_guard))


if __name__ == "__main__":
    raise SystemExit(main())
