#!/usr/bin/env python3
"""W78 overlay generator (evaluation only): derive the isolated Catmull-Rom
bake overlay from the production src/geometry/bake.cpp by exact anchored
replacements. Nothing in the repository is modified; the overlay and its
unified diff are written under the caller's (fresh W78) root.

The overlay changes ONLY level-0 source sampling:
  * inserts sampleCatmullRom (separable Catmull-Rom 4x4, mirroring
    sampleBilinear's domain/clamp rules, with a fixed bilinear fallback
    whenever the 4x4 neighbourhood would leave the image), and
  * routes the bake loop's sample call through it iff the chosen pyramid
    level index is 0; every other level keeps production sampleBilinear.
No clamping of the reconstructed value is performed (overshoot above or
below the neighbourhood range is preserved in the float texture; the
exporter's linearToSrgb8 clamp01 is the only later clamp).

Usage:
  python tools/w78_gen_overlay.py --bake src/geometry/bake.cpp \
      --out D:/ARCMesh/W78-.../overlay/bake_cr.cpp
Exit: 0 wrote overlay + .diff, 2 anchor mismatch (fail closed).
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
NEW_SAMPLE = (
    "                    Vec3 colour;\n"
    "                    // W78 overlay: separable Catmull-Rom at level 0 only;\n"
    "                    // production bilinear at every other level.\n"
    "                    const bool sampled =\n"
    "                        levelIndex == 0\n"
    "                            ? sampleCatmullRom(level.image, levelU, levelV, colour)\n"
    "                            : sampleBilinear(level.image, levelU, levelV, colour);\n"
    "                    if (!sampled) {"
)

INSERT = r'''// W78 generated overlay (tools/w78_gen_overlay.py): separable Catmull-Rom
// 4x4 reconstruction with the Catmull-Rom kernel (a = -0.5). Domain and
// clamping rules are identical to sampleBilinear. When the full 4x4
// neighbourhood (x0-1 .. x0+2, y0-1 .. y0+2 around the floor cell) lies
// inside the image the bicubic value is returned UNCLAMPED: it may overshoot
// the neighbourhood range or leave [0, 1], and that overshoot is preserved
// in the float texture (the exporter's clamp01 in linearToSrgb8 is the only
// later clamp). Near any border the sampler falls back to sampleBilinear,
// so the level-0 kernel is Catmull-Rom in the interior and bilinear within
// one pixel of the edge.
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

def fail(msg):
    print(f"ABORT w78_gen_overlay: {msg}")
    return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bake", default="src/geometry/bake.cpp")
    ap.add_argument("--out", required=True)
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
    if ".fx" in INSERT:
        return fail("internal error: stray token in insert block")
    out_text = text.replace(ANCHOR_INSERT_BEFORE, INSERT + ANCHOR_INSERT_BEFORE, 1)
    out_text = out_text.replace(OLD_LEVEL, NEW_LEVEL, 1)
    out_text = out_text.replace(OLD_SAMPLE, NEW_SAMPLE, 1)
    if "sampleCatmullRom" not in out_text or "levelIndex == 0" not in out_text:
        return fail("patched text missing expected symbols")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8", newline="\n")
    diff = difflib.unified_diff(
        text.splitlines(keepends=True), out_text.splitlines(keepends=True),
        fromfile=str(src_path.as_posix()), tofile=out_path.as_posix(), n=3)
    diff_path = out_path.with_suffix(".diff")
    diff_path.write_text("".join(diff), encoding="utf-8", newline="\n")
    hunks = sum(1 for line in diff_path.read_text(encoding="utf-8").splitlines()
                if line.startswith("@@"))
    print(f"[w78_gen_overlay] wrote {out_path.as_posix()} diff_hunks={hunks} "
          f"prod_bytes={len(raw)} overlay_bytes={out_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
