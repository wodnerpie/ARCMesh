#!/usr/bin/env python3
"""W87 probe derivation (evaluation tooling): generate tools/w87_probe.cpp
from the frozen tools/w84_probe.cpp (reused by reference, never edited)
by the explicit anchored replacements below, each asserted to occur the
expected number of times (fail closed). The W87 probe differs from its
W84 source only in: the kernel set (0 bilinear / 5 renormalized
bilinear; conn/fp recording retained for the 4x4 proxy comparison but
never linked as a bake arm), the renormalized sampler + controls +
native weight/accepted-mask/normalized-weight recording, integrated
sine sources, fresh disjoint dev/prospective fixture parameters, and
w87 output naming. All other scene/bake-replication/metric code is the
W84 source verbatim.

Usage: python tools/w87_make_probe.py [--src tools/w84_probe.cpp]
       [--out tools/w87_probe.cpp]
Exit: 0 wrote probe, 2 anchor mismatch.
"""
import argparse
from pathlib import Path

RENORM_SAMPLER = r'''
// --- W87 renormalized bilinear (probe replication) -------------------------
// Mirrors tools/w87_gen_overlay.py's sampleRenormalizedBilinear exactly:
// level-0 taps (x0,y0),(x1,y0),(x0,y1),(x1,y1) with the original
// production bilinear weights; a tap is valid iff its production
// depth-map entry (renderUntextured seam) is valid, finite and > 0.
// Partial positive-weight support -> renormalize over the valid
// positive taps; all-valid / zero-support / missing-depth /
// dimension-mismatch / bad input -> exact sampleLevelBilinear.
enum class RenormCat : std::uint8_t {
    NotL0 = 0,
    RenormPartial = 1,
    AllValidExact = 2,
    ZeroSupportExact = 3,
    MissingDepthExact = 4,
    DimMismatchExact = 5,
    BadInput = 6,
};

struct RenormInfo {
    RenormCat cat = RenormCat::BadInput;
    std::uint8_t validMask = 0;    // bit i: tap i depth-valid (any weight)
    std::uint8_t positiveMask = 0; // bit i: tap i bilinear weight > 0
    double validWeightSum = 0.0;   // sum of weights over valid positive taps
};

[[nodiscard]] RenormInfo renormInfoProbe(const LinearImage& image, double u, double v,
                                         const SweepPixel* depthMap, std::uint32_t camW,
                                         std::uint32_t camH)
{
    RenormInfo info;
    constexpr double kEps = 1e-4;
    if (image.width == 0 || image.height == 0 || !std::isfinite(u) || !std::isfinite(v)) {
        info.cat = RenormCat::BadInput;
        return info;
    }
    const double maxX = static_cast<double>(image.width) - 1.0;
    const double maxY = static_cast<double>(image.height) - 1.0;
    if (u < -kEps || v < -kEps || u > maxX + kEps || v > maxY + kEps) {
        info.cat = RenormCat::BadInput;
        return info;
    }
    u = std::clamp(u, 0.0, maxX);
    v = std::clamp(v, 0.0, maxY);
    if (depthMap == nullptr) {
        info.cat = RenormCat::MissingDepthExact;
        return info;
    }
    if (camW != image.width || camH != image.height) {
        info.cat = RenormCat::DimMismatchExact;
        return info;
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
    bool anyPositiveValid = false;
    bool anyPositiveInvalid = false;
    for (std::size_t tap = 0; tap < 4; ++tap) {
        if (tapW[tap] > 0.0) {
            info.positiveMask = static_cast<std::uint8_t>(
                info.positiveMask | (1u << tap));
        }
        const SweepPixel& entry =
            depthMap[static_cast<std::size_t>(tapY[tap]) * camW +
                     static_cast<std::size_t>(tapX[tap])];
        const bool validTap = entry.valid && std::isfinite(entry.depth) && entry.depth > 0.0;
        if (validTap) {
            info.validMask = static_cast<std::uint8_t>(info.validMask | (1u << tap));
            if (tapW[tap] > 0.0) {
                anyPositiveValid = true;
                info.validWeightSum += tapW[tap];
            }
        } else if (tapW[tap] > 0.0) {
            anyPositiveInvalid = true;
        }
    }
    if (!anyPositiveValid) {
        info.cat = RenormCat::ZeroSupportExact;
    } else if (!anyPositiveInvalid) {
        info.cat = RenormCat::AllValidExact;
    } else {
        info.cat = RenormCat::RenormPartial;
    }
    return info;
}

[[nodiscard]] bool sampleRenormProbe(const LinearImage& image, double u, double v,
                                     const SweepPixel* depthMap, std::uint32_t camW,
                                     std::uint32_t camH, Vec3& colour, RenormCat* catOut,
                                     RenormInfo* infoOut = nullptr)
{
    const RenormInfo info = renormInfoProbe(image, u, v, depthMap, camW, camH);
    if (catOut != nullptr) *catOut = info.cat;
    if (infoOut != nullptr) *infoOut = info;
    if (info.cat != RenormCat::RenormPartial) {
        return sampleLevelBilinear(image, u, v, colour);
    }
    const double cu = std::clamp(u, 0.0, static_cast<double>(image.width) - 1.0);
    const double cv = std::clamp(v, 0.0, static_cast<double>(image.height) - 1.0);
    const auto x0 = static_cast<std::uint32_t>(std::floor(cu));
    const auto y0 = static_cast<std::uint32_t>(std::floor(cv));
    const auto x1 = std::min(x0 + 1, image.width - 1);
    const auto y1 = std::min(y0 + 1, image.height - 1);
    const double fx = cu - static_cast<double>(x0);
    const double fy = cv - static_cast<double>(y0);
    const std::uint32_t tapX[4] = {x0, x1, x0, x1};
    const std::uint32_t tapY[4] = {y0, y0, y1, y1};
    const double tapW[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                            (1.0 - fx) * fy, fx * fy};
    const float* tapP[4] = {image.pixel(x0, y0), image.pixel(x1, y0),
                            image.pixel(x0, y1), image.pixel(x1, y1)};
    double sum0 = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;
    for (std::size_t tap = 0; tap < 4; ++tap) {
        if (!(tapW[tap] > 0.0)) continue;
        if ((info.validMask & (1u << tap)) == 0) continue;
        (void)tapX;
        (void)tapY;
        sum0 += tapW[tap] * static_cast<double>(tapP[tap][0]);
        sum1 += tapW[tap] * static_cast<double>(tapP[tap][1]);
        sum2 += tapW[tap] * static_cast<double>(tapP[tap][2]);
    }
    colour = Vec3{sum0 / info.validWeightSum, sum1 / info.validWeightSum,
                  sum2 / info.validWeightSum};
    return true;
}

'''

RENORM_CONTROLS = r'''
    // W87 synthetic renormalized-bilinear controls: fabricated 8x8
    // image/depth-map only. Each scenario asserts its RenormCat and the
    // value against exact bilinear (exact paths) or an independently
    // computed renormalized expectation (partial paths).
    struct RenormControlResult {
        RenormCat cat = RenormCat::BadInput;
        bool ok = false;
        double diffVsBil = 0.0;
        double diffVsExpected = 0.0;
    };
    const auto runRenormControl = [&](int kind) {
        RenormControlResult res;
        LinearImage img;
        img.width = 8;
        img.height = 8;
        img.rgba.assign(64 * 4, 1.0f);
        for (std::uint32_t y = 0; y < 8; ++y) {
            for (std::uint32_t x = 0; x < 8; ++x) {
                float* p = img.pixel(x, y);
                p[0] = 0.08f * static_cast<float>(x) + 0.05f * static_cast<float>(y);
                p[1] = 0.30f + 0.06f * static_cast<float>(x) - 0.03f * static_cast<float>(y);
                p[2] = 0.75f - 0.05f * static_cast<float>(x) + 0.04f * static_cast<float>(y);
            }
        }
        std::vector<SweepPixel> dmap(64);
        for (auto& e : dmap) {
            e.valid = true;
            e.depth = 5.0;
            e.inverseDepth = 0.2;
        }
        const SweepPixel* dptr = dmap.data();
        std::uint32_t camW = 8;
        std::uint32_t camH = 8;
        double u = 3.4;
        double v = 3.6;
        // Taps at (3.4,3.6): (3,3) .24, (4,3) .16, (3,4) .36, (4,4) .24.
        const auto tapIdx = [](std::uint32_t x, std::uint32_t y) { return y * 8 + x; };
        switch (kind) {
        case 0: break; // all valid -> exact
        case 1: dmap[tapIdx(4, 4)].valid = false; break; // partial
        case 2:
            dmap[tapIdx(3, 3)].valid = false;
            dmap[tapIdx(4, 3)].valid = false;
            dmap[tapIdx(3, 4)].valid = false;
            dmap[tapIdx(4, 4)].valid = false;
            break; // zero support -> exact
        case 3: dptr = nullptr; break; // missing depth -> exact
        case 4: camW = 4; camH = 4; break; // dim mismatch -> exact
        case 5:
            u = 3.0; // fx = 0: taps (4,3),(4,4) have zero weight
            dmap[tapIdx(4, 3)].valid = false;
            dmap[tapIdx(4, 4)].valid = false;
            break; // only zero-weight taps invalid -> exact (all-valid active)
        case 6: dmap[tapIdx(3, 4)].depth = std::numeric_limits<double>::quiet_NaN(); break;
        case 7:
            dmap[tapIdx(4, 3)].valid = false;
            dmap[tapIdx(3, 4)].valid = false;
            dmap[tapIdx(4, 4)].valid = false;
            break; // partial, one valid positive tap remains
        default: break;
        }
        Vec3 got, bil;
        const bool gOk = sampleRenormProbe(img, u, v, dptr, camW, camH, got, &res.cat);
        const bool bOk = sampleLevelBilinear(img, u, v, bil);
        res.ok = gOk && bOk;
        if (gOk && bOk) {
            res.diffVsBil = std::max({std::fabs(got.x - bil.x), std::fabs(got.y - bil.y),
                                      std::fabs(got.z - bil.z)});
        }
        // Independent expectation: bilinear unless partial, else the
        // renormalized weighted mean over valid positive taps.
        Vec3 expected = bil;
        if (res.cat == RenormCat::RenormPartial) {
            const RenormInfo inf = renormInfoProbe(img, u, v, dptr, camW, camH);
            const double cu = std::clamp(u, 0.0, 7.0);
            const double cv = std::clamp(v, 0.0, 7.0);
            const auto x0 = static_cast<std::uint32_t>(std::floor(cu));
            const auto y0 = static_cast<std::uint32_t>(std::floor(cv));
            const auto x1 = std::min(x0 + 1, img.width - 1);
            const auto y1 = std::min(y0 + 1, img.height - 1);
            const double fx = cu - static_cast<double>(x0);
            const double fy = cv - static_cast<double>(y0);
            const std::uint32_t tx[4] = {x0, x1, x0, x1};
            const std::uint32_t ty[4] = {y0, y0, y1, y1};
            const double tw[4] = {(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy),
                                  (1.0 - fx) * fy, fx * fy};
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (std::size_t tap = 0; tap < 4; ++tap) {
                if ((inf.validMask & (1u << tap)) == 0 || !(tw[tap] > 0.0)) continue;
                const float* p = img.pixel(tx[tap], ty[tap]);
                s0 += tw[tap] * p[0];
                s1 += tw[tap] * p[1];
                s2 += tw[tap] * p[2];
            }
            expected = Vec3{s0 / inf.validWeightSum, s1 / inf.validWeightSum,
                            s2 / inf.validWeightSum};
        }
        if (gOk && bOk) {
            res.diffVsExpected = std::max({std::fabs(got.x - expected.x),
                                           std::fabs(got.y - expected.y),
                                           std::fabs(got.z - expected.z)});
        }
        return res;
    };
    const RenormControlResult rnCtlAllValid = runRenormControl(0);
    const RenormControlResult rnCtlPartial = runRenormControl(1);
    const RenormControlResult rnCtlZeroSupport = runRenormControl(2);
    const RenormControlResult rnCtlMissingDepth = runRenormControl(3);
    const RenormControlResult rnCtlDimMismatch = runRenormControl(4);
    const RenormControlResult rnCtlZeroWeightInvalid = runRenormControl(5);
    const RenormControlResult rnCtlBadDepthPartial = runRenormControl(6);
    const RenormControlResult rnCtlOneValidLeft = runRenormControl(7);

'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="tools/w84_probe.cpp")
    ap.add_argument("--out", default="tools/w87_probe.cpp")
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    if not src.is_file():
        print(f"ABORT w87_make_probe: source not found: {src}")
        return 2
    text = src.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")

    def rep(old, new, count=1, name="anchor"):
        nonlocal text
        found = text.count(old)
        if found != count:
            print(f"ABORT w87_make_probe: {name} occurs {found} (expected {count})")
            raise SystemExit(2)
        text = text.replace(old, new, count if count else -1)

    # Global rename of the W84 probe identity (kernel macro, output
    # prefixes, comments); historical w82/w79 references are untouched.
    text = text.replace("W84", "W87").replace("w84", "w87")

    header_old = text.split("#include \"app/surface_export.h\"", 1)[0]
    header_new = (
        "// W87 renormalized-bilinear probe (evaluation only; never part of\n"
        "// the product), derived from the W84 probe source by\n"
        "// tools/w87_make_probe.py (explicit anchored replacements, fail\n"
        "// closed). One probe binary is built per bake arm: production\n"
        "// bilinear (kernelId 0) and the W87 renormalized-bilinear overlay\n"
        "// from tools/w87_gen_overlay.py (kernelId 5, candidate). Every\n"
        "// binary records level-0 samples under bilinear, renormalized\n"
        "// bilinear, unconditional CR and the frozen W84 4x4 footprint\n"
        "// category for paired comparisons; the linked bake itself\n"
        "// produces the decoded-GLB evidence for its own arm. Native\n"
        "// candidate weights, accepted masks (anchor/contributor/\n"
        "// disagreement/cap) and normalized contributions are recorded\n"
        "// per (view, texel) alongside the samples.\n"
        "//\n"
        "// Scenes are the W84 nine-variant co-located panels (exact\n"
        "// subdivisions) plus the W84 common fixtures (continuous\n"
        "// controls, slit pairs, close pair, curl, disconnected pair)\n"
        "// under fresh disjoint W87 dev/prospective parameters.\n"
        "// Modes: (default) full run; --geometry-only; --timing-only.\n"
    )
    text = header_new + "#include \"app/surface_export.h\"" + text.split(
        "#include \"app/surface_export.h\"", 1)[1]

    rep(
        '#ifndef W87_KERNEL\n#define W87_KERNEL 0\n#endif\n'
        'static_assert(W87_KERNEL == 0 || W87_KERNEL == 3 || W87_KERNEL == 4,\n'
        '              "W87_KERNEL must be 0 (bilinear), 3 (frozen W82 connectivity) "\n'
        '              "or 4 (W87 projected-footprint)");\n'
        'constexpr int kKernelId = W87_KERNEL;\n'
        'constexpr bool kConnKernel = kKernelId == 3;\n'
        'constexpr bool kFpKernel = kKernelId == 4;\n'
        'constexpr const char* kKernelName = kFpKernel   ? "footprintguarded-catmullrom-overlay"\n'
        '                                    : kConnKernel ? "connectivityguarded-catmullrom-overlay"\n'
        '                                                  : "bilinear-prod";',
        '#ifndef W87_KERNEL\n#define W87_KERNEL 0\n#endif\n'
        'static_assert(W87_KERNEL == 0 || W87_KERNEL == 5,\n'
        '              "W87_KERNEL must be 0 (bilinear) or 5 (renormalized bilinear)");\n'
        'constexpr int kKernelId = W87_KERNEL;\n'
        'constexpr bool kConnKernel = false; // recorded only (W84/W82 diagnostics)\n'
        'constexpr bool kFpKernel = false;   // recorded only (4x4 proxy)\n'
        'constexpr bool kRenormKernel = kKernelId == 5;\n'
        'constexpr const char* kKernelName = kRenormKernel ? "renormalized-bilinear-overlay"\n'
        '                                                  : "bilinear-prod";',
        name="kernel_block")

    # Fresh prospective SceneParams defaults.
    for old, new in [
        ("double sineFx[3] = {1.20, 1.85, 2.35};", "double sineFx[3] = {1.32, 1.97, 2.48};"),
        ("double sineFy[3] = {0.95, 1.25, 1.45};", "double sineFy[3] = {1.02, 1.18, 1.58};"),
        ("double sinePhase[3] = {-0.6, 1.4, 0.3};", "double sinePhase[3] = {-1.1, 0.6, 2.0};"),
        ("double sineAmp = 0.32;", "double sineAmp = 0.31;"),
        ("double smoothFx[3] = {0.31, 0.39, 0.48};", "double smoothFx[3] = {0.36, 0.44, 0.52};"),
        ("double smoothFy[3] = {0.27, 0.33, 0.24};", "double smoothFy[3] = {0.29, 0.31, 0.27};"),
        ("double smoothPhase[3] = {0.9, -1.1, 0.2};", "double smoothPhase[3] = {-0.7, 1.2, -0.4};"),
        ("double smoothAmp = 0.30;", "double smoothAmp = 0.29;"),
        ("double edgeTilt = 1.05;", "double edgeTilt = 0.92;"),
        ("double edgeOffset = -0.05;", "double edgeOffset = 0.08;"),
        ("double fineX = 17.0;", "double fineX = 18.5;"),
        ("double fineY = 13.5;", "double fineY = 12.8;"),
        ("double bgPlaneZ = 2.5;", "double bgPlaneZ = 2.7;"),
        ("double panelCx = 0.0, panelCy = -1.70;", "double panelCx = -0.12, panelCy = -1.58;"),
        ("double contCurvedCx = -2.30, contCurvedCy = -1.70;", "double contCurvedCx = -2.18, contCurvedCy = -1.82;"),
        ("double contPlanarCx = 2.30, contPlanarCy = -1.70;", "double contPlanarCx = 2.42, contPlanarCy = -1.52;"),
        ("double slitSubX0 = -3.00, slitSubX1 = -0.55;", "double slitSubX0 = -2.88, slitSubX1 = -0.68;"),
        ("double slitWideX0 = -0.25, slitWideX1 = 2.20;", "double slitWideX0 = -0.38, slitWideX1 = 2.08;"),
        ("double slitY0 = 0.72, slitSubGap = 0.018, slitWideGap = 0.14;", "double slitY0 = 0.80, slitSubGap = 0.013, slitWideGap = 0.19;"),
        ("double closeCx = 0.0, closeCy = -0.35;", "double closeCx = 0.14, closeCy = -0.28;"),
        ("double closeDx = 0.18, closeDy = 0.10, closeDz = 0.07;", "double closeDx = 0.24, closeDy = 0.05, closeDz = 0.11;"),
        ("double curlY0 = 1.78, curlY1 = 2.48, curlStepDeg = 35.0;", "double curlY0 = 1.66, curlY1 = 2.36, curlStepDeg = 33.0;"),
        ("double discDx = 0.0, discDy = 0.0;", "double discDx = -0.10, discDy = 0.09;"),
    ]:
        rep(old, new, name=f"scene_default:{old[:30]}")

    # Fresh disjoint dev overrides.
    for old, new in [
        ("params.panelCx = 0.08; params.panelCy = -1.62;", "params.panelCx = 0.22; params.panelCy = -1.74;"),
        ("params.contCurvedCx = -2.42; params.contCurvedCy = -1.58;", "params.contCurvedCx = -2.34; params.contCurvedCy = -1.46;"),
        ("params.contPlanarCx = 2.42; params.contPlanarCy = -1.58;", "params.contPlanarCx = 2.30; params.contPlanarCy = -1.86;"),
        ("params.slitSubX0 = -3.08; params.slitSubX1 = -0.70;", "params.slitSubX0 = -3.12; params.slitSubX1 = -0.52;"),
        ("params.slitWideX0 = -0.30; params.slitWideX1 = 2.05;", "params.slitWideX0 = -0.12; params.slitWideX1 = 2.26;"),
        ("params.slitY0 = 0.66; params.slitSubGap = 0.014; params.slitWideGap = 0.17;", "params.slitY0 = 0.58; params.slitSubGap = 0.022; params.slitWideGap = 0.12;"),
        ("params.closeCx = 0.10; params.closeCy = -0.42;", "params.closeCx = -0.08; params.closeCy = -0.50;"),
        ("params.closeDx = 0.22; params.closeDy = 0.12; params.closeDz = 0.09;", "params.closeDx = 0.16; params.closeDy = 0.06; params.closeDz = 0.06;"),
        ("params.curlY0 = 1.72; params.curlY1 = 2.42; params.curlStepDeg = 38.0;", "params.curlY0 = 1.84; params.curlY1 = 2.54; params.curlStepDeg = 41.0;"),
        ("params.discDx = 0.12; params.discDy = -0.08;", "params.discDx = 0.20; params.discDy = 0.14;"),
        ("params.sineFx[0] = 1.05; params.sineFx[1] = 1.65; params.sineFx[2] = 2.05;", "params.sineFx[0] = 1.18; params.sineFx[1] = 1.78; params.sineFx[2] = 2.22;"),
        ("params.sineFy[0] = 0.85; params.sineFy[1] = 1.15; params.sineFy[2] = 1.30;", "params.sineFy[0] = 0.92; params.sineFy[1] = 1.08; params.sineFy[2] = 1.42;"),
        ("params.sinePhase[0] = 0.4; params.sinePhase[1] = -0.9; params.sinePhase[2] = 1.7;", "params.sinePhase[0] = -0.2; params.sinePhase[1] = 1.1; params.sinePhase[2] = -1.4;"),
        ("params.sineAmp = 0.30;", "params.sineAmp = 0.33;"),
        ("params.smoothPhase[0] = -0.4; params.smoothPhase[1] = 0.7; params.smoothPhase[2] = -1.3;", "params.smoothPhase[0] = 0.5; params.smoothPhase[1] = -0.8; params.smoothPhase[2] = 1.0;"),
    ]:
        rep(old, new, name=f"dev_override:{old[:30]}")

    # Fresh cameras (prospective block, then dev block).
    prosp_old = (
        '            {"bake0_front", 1, {0.3, -0.6, -6.6}, {0.0, 0.15, 0.3}, 168, 124, 132.0, 124.0, 83.25, 61.25, {}, false},\n'
        '            {"bake1_weststeep", 2, {-5.0, -1.4, -3.8}, {-0.5, 0.25, 0.25}, 164, 122, 128.0, 120.0, 81.25, 60.25, {}, false},\n'
        '            {"bake2_eaststeep_radial", 3, {3.1, -2.2, -5.6}, {-0.1, 0.1, 0.35}, 156, 116, 124.0, 126.0, 77.25, 57.25, {-0.040, 0.006, 0.0, 0.0}, true},\n'
        '            {"bake3_up_radial", 4, {-1.7, -3.1, -5.4}, {0.1, 0.2, 0.35}, 152, 112, 120.0, 112.0, 75.25, 55.25, {0.035, -0.005, 0.0003, -0.0004}, true},\n'
        '            {"bake4_low", 5, {2.2, 2.8, -5.8}, {0.0, -0.2, 0.35}, 160, 118, 126.0, 118.0, 79.25, 58.25, {}, false},\n'
        '            {"bake6_closeup", 6, {-0.6, 0.7, -3.0}, {-0.4, -0.3, 0.45}, 190, 140, 300.0, 260.0, 94.25, 69.25, {}, false},\n'
        '        };\n'
        '        heldDefs = {\n'
        '            {"held0", 101, {0.9, -0.9, -6.6}, {0.0, 0.1, 0.35}, 168, 126, 132.0, 124.0, 83.25, 62.25, {}, false},\n'
        '            {"held1_radial", 102, {1.6, 1.2, -6.4}, {-0.1, 0.05, 0.35}, 160, 120, 124.0, 126.0, 79.25, 59.25, {-0.038, -0.005, 0.0002, -0.0003}, true},\n'
        '            {"held2", 103, {-3.2, 2.2, -5.4}, {0.3, 0.3, 0.3}, 172, 128, 130.0, 120.0, 85.25, 63.25, {}, false},'
    )
    prosp_new = (
        '            {"bake0_front", 1, {0.6, -0.9, -6.4}, {0.1, 0.0, 0.3}, 168, 124, 132.0, 124.0, 83.25, 61.25, {}, false},\n'
        '            {"bake1_weststeep", 2, {-4.7, -1.1, -4.0}, {-0.3, 0.4, 0.25}, 164, 122, 128.0, 120.0, 81.25, 60.25, {}, false},\n'
        '            {"bake2_eaststeep_radial", 3, {3.4, -1.9, -5.4}, {-0.1, 0.1, 0.35}, 156, 116, 124.0, 126.0, 77.25, 57.25, {-0.045, 0.008, 0.0, 0.0}, true},\n'
        '            {"bake3_up_radial", 4, {-1.4, -3.4, -5.2}, {0.1, 0.2, 0.35}, 152, 112, 120.0, 112.0, 75.25, 55.25, {0.028, -0.004, 0.0005, -0.0002}, true},\n'
        '            {"bake4_low", 5, {2.5, 2.5, -5.6}, {0.0, -0.2, 0.35}, 160, 118, 126.0, 118.0, 79.25, 58.25, {}, false},\n'
        '            {"bake6_closeup", 6, {-0.9, 0.9, -3.3}, {-0.4, -0.3, 0.45}, 190, 140, 300.0, 260.0, 94.25, 69.25, {}, false},\n'
        '        };\n'
        '        heldDefs = {\n'
        '            {"held0", 101, {1.2, -1.2, -6.4}, {0.0, 0.1, 0.35}, 168, 126, 132.0, 124.0, 83.25, 62.25, {}, false},\n'
        '            {"held1_radial", 102, {1.9, 0.9, -6.2}, {-0.1, 0.05, 0.35}, 160, 120, 124.0, 126.0, 79.25, 59.25, {-0.042, -0.003, 0.0002, -0.0003}, true},\n'
        '            {"held2", 103, {-3.5, 1.9, -5.2}, {0.3, 0.3, 0.3}, 172, 128, 130.0, 120.0, 85.25, 63.25, {}, false},'
    )
    rep(prosp_old, prosp_new, name="prospective_cameras")
    devcam_old = (
        '            {"bake0_front", 1, {0.9, -0.2, -6.2}, {0.1, 0.2, 0.3}, 168, 124, 132.0, 124.0, 83.25, 61.25, {}, false},\n'
        '            {"bake1_weststeep", 2, {-4.6, -1.0, -4.2}, {-0.5, 0.3, 0.25}, 164, 122, 128.0, 120.0, 81.25, 60.25, {}, false},\n'
        '            {"bake2_eaststeep_radial", 3, {3.4, -1.8, -5.2}, {-0.1, 0.1, 0.35}, 156, 116, 124.0, 126.0, 77.25, 57.25, {-0.035, 0.004, 0.0, 0.0}, true},\n'
        '            {"bake3_up_radial", 4, {-1.4, -3.3, -5.0}, {0.1, 0.2, 0.35}, 152, 112, 120.0, 112.0, 75.25, 55.25, {0.030, -0.004, 0.0002, -0.0003}, true},\n'
        '            {"bake4_low", 5, {1.8, 3.0, -5.4}, {0.0, -0.2, 0.35}, 160, 118, 126.0, 118.0, 79.25, 58.25, {}, false},\n'
        '            {"bake6_closeup", 6, {-0.4, 0.5, -3.2}, {-0.3, -0.4, 0.45}, 190, 140, 300.0, 260.0, 94.25, 69.25, {}, false},\n'
        '        };\n'
        '        heldDefs = {\n'
        '            {"held0", 101, {1.3, -0.5, -6.2}, {0.1, 0.1, 0.35}, 168, 126, 132.0, 124.0, 83.25, 62.25, {}, false},\n'
        '            {"held1_radial", 102, {1.2, 1.6, -6.0}, {-0.1, 0.05, 0.35}, 160, 120, 124.0, 126.0, 79.25, 59.25, {-0.033, -0.004, 0.0002, -0.0003}, true},\n'
        '            {"held2", 103, {-2.8, 2.5, -5.0}, {0.3, 0.3, 0.3}, 172, 128, 130.0, 120.0, 85.25, 63.25, {}, false},'
    )
    devcam_new = (
        '            {"bake0_front", 1, {1.2, 0.1, -6.0}, {-0.1, 0.3, 0.3}, 168, 124, 132.0, 124.0, 83.25, 61.25, {}, false},\n'
        '            {"bake1_weststeep", 2, {-4.3, -1.7, -4.4}, {-0.5, 0.3, 0.25}, 164, 122, 128.0, 120.0, 81.25, 60.25, {}, false},\n'
        '            {"bake2_eaststeep_radial", 3, {2.8, -2.5, -5.8}, {-0.1, 0.1, 0.35}, 156, 116, 124.0, 126.0, 77.25, 57.25, {-0.031, 0.003, 0.0, 0.0}, true},\n'
        '            {"bake3_up_radial", 4, {-2.0, -2.8, -5.7}, {0.1, 0.2, 0.35}, 152, 112, 120.0, 112.0, 75.25, 55.25, {0.041, -0.006, -0.0002, 0.0005}, true},\n'
        '            {"bake4_low", 5, {1.5, 3.2, -5.6}, {0.0, -0.2, 0.35}, 160, 118, 126.0, 118.0, 79.25, 58.25, {}, false},\n'
        '            {"bake6_closeup", 6, {-0.2, 0.2, -3.5}, {-0.3, -0.4, 0.45}, 190, 140, 300.0, 260.0, 94.25, 69.25, {}, false},\n'
        '        };\n'
        '        heldDefs = {\n'
        '            {"held0", 101, {0.7, -1.5, -6.0}, {0.1, 0.1, 0.35}, 168, 126, 132.0, 124.0, 83.25, 62.25, {}, false},\n'
        '            {"held1_radial", 102, {1.2, 1.4, -6.1}, {-0.1, 0.05, 0.35}, 160, 120, 124.0, 126.0, 79.25, 59.25, {-0.036, -0.007, 0.0002, -0.0003}, true},\n'
        '            {"held2", 103, {-2.5, 2.8, -4.8}, {0.3, 0.3, 0.3}, 172, 128, 130.0, 120.0, 85.25, 63.25, {}, false},'
    )
    rep(devcam_old, devcam_new, name="dev_cameras")

    # Renorm sampler insert before the CR probe comment.
    rep("// Probe-side separable Catmull-Rom (a = -0.5), math-identical to the",
        RENORM_SAMPLER + "// Probe-side separable Catmull-Rom (a = -0.5), math-identical to the",
        name="renorm_sampler_insert")

    # RenormStats + Replication fields.
    rep("struct Replication {",
        "struct RenormStats {\n"
        "    std::size_t l0 = 0, partial = 0, allValid = 0, zeroSupport = 0;\n"
        "    std::size_t missingDepth = 0, dimMismatch = 0, badInput = 0;\n"
        "    double fallbackDiffVsBilMax = 0.0;\n"
        "    std::size_t missingDepthChecked = 0;\n"
        "    double missingDepthDiffVsBilMax = 0.0;\n"
        "    std::size_t dimMismatchChecked = 0;\n"
        "    double dimMismatchDiffVsBilMax = 0.0;\n"
        "    std::size_t partialDiffBilNonzero = 0;\n"
        "    double partialDiffBilMax = 0.0;\n"
        "};\n\n"
        "struct Replication {",
        name="renorm_stats_struct")
    rep("    std::vector<float> viewSamplesL0Fp; // views * count * 3, level-0 footprint-guarded CR\n",
        "    std::vector<float> viewSamplesL0Fp; // views * count * 3, level-0 footprint-guarded CR\n"
        "    std::vector<float> viewSamplesL0Renorm; // views * count * 3, level-0 renormalized bilinear\n"
        "    std::vector<std::uint8_t> viewRenormCat; // views * count, RenormCat at level 0\n"
        "    std::vector<std::uint8_t> viewRenormValidMask; // views * count, tap-valid bits\n"
        "    std::vector<std::uint8_t> viewRenormPositiveMask; // views * count, positive-weight bits\n"
        "    std::vector<float> viewWeight; // views * count, native candidate weight (0 if none)\n"
        "    std::vector<std::uint8_t> viewAccepted; // 0 none,1 anchor,2 contributor,3 disagreement,4 cap-dropped\n"
        "    std::vector<float> viewNormWeight; // views * count, normalized accepted weight\n",
        name="replication_fields")
    rep("    FpStats fpStats; // W87 footprint categories + exactness aggregates\n",
        "    FpStats fpStats; // W87 footprint categories + exactness aggregates\n"
        "    RenormStats renormStats; // W87 renormalized categories + exactness aggregates\n",
        name="replication_stats_field")
    rep("    rep.viewSamplesL0Fp.assign(views.size() * count * 3, 0.0f);\n",
        "    rep.viewSamplesL0Fp.assign(views.size() * count * 3, 0.0f);\n"
        "    rep.viewSamplesL0Renorm.assign(views.size() * count * 3, 0.0f);\n"
        "    rep.viewRenormCat.assign(views.size() * count, 0);\n"
        "    rep.viewRenormValidMask.assign(views.size() * count, 0);\n"
        "    rep.viewRenormPositiveMask.assign(views.size() * count, 0);\n"
        "    rep.viewWeight.assign(views.size() * count, 0.0f);\n"
        "    rep.viewAccepted.assign(views.size() * count, 0);\n"
        "    rep.viewNormWeight.assign(views.size() * count, 0.0f);\n",
        name="replication_inits")

    # Chosen-level renorm branch.
    rep("            if (level == 0 && kConnKernel) {",
        "            if (level == 0 && kRenormKernel) {\n"
        "                RenormCat rcat = RenormCat::NotL0;\n"
        "                chosenOk = sampleRenormProbe(lvl.image, levelU, levelV, view.depthMap,\n"
        "                                             view.camera.width, view.camera.height, colour, &rcat);\n"
        "            } else if (level == 0 && kConnKernel) {",
        name="chosen_renorm_branch")

    # Renorm L0 recording before the exposure block.
    renorm_record = r'''            // W87 renormalized level-0 sample (recorded in every binary):
            // exact bilinear on every non-partial path (verified below),
            // renormalized only on partial positive-weight support.
            RenormCat renormCat = RenormCat::BadInput;
            RenormInfo renormInfo;
            Vec3 colourL0Renorm;
            const bool l0RenormOk = sampleRenormProbe(
                base.image, projected.u, projected.v, view.depthMap, view.camera.width,
                view.camera.height, colourL0Renorm, &renormCat, &renormInfo);
            ++rep.renormStats.l0;
            switch (renormCat) {
            case RenormCat::RenormPartial: ++rep.renormStats.partial; break;
            case RenormCat::AllValidExact: ++rep.renormStats.allValid; break;
            case RenormCat::ZeroSupportExact: ++rep.renormStats.zeroSupport; break;
            case RenormCat::MissingDepthExact: ++rep.renormStats.missingDepth; break;
            case RenormCat::DimMismatchExact: ++rep.renormStats.dimMismatch; break;
            case RenormCat::BadInput: ++rep.renormStats.badInput; break;
            case RenormCat::NotL0: break;
            }
            if (l0BilOk && l0RenormOk) {
                const double dBilR = std::max({std::fabs(colourL0Renorm.x - colourL0Bil.x),
                                               std::fabs(colourL0Renorm.y - colourL0Bil.y),
                                               std::fabs(colourL0Renorm.z - colourL0Bil.z)});
                if (renormCat == RenormCat::RenormPartial) {
                    if (dBilR > 0.0) ++rep.renormStats.partialDiffBilNonzero;
                    rep.renormStats.partialDiffBilMax =
                        std::max(rep.renormStats.partialDiffBilMax, dBilR);
                } else {
                    rep.renormStats.fallbackDiffVsBilMax =
                        std::max(rep.renormStats.fallbackDiffVsBilMax, dBilR);
                }
                Vec3 colourNullR;
                RenormCat nullCatR = RenormCat::NotL0;
                if (sampleRenormProbe(base.image, projected.u, projected.v, nullptr,
                                      view.camera.width, view.camera.height, colourNullR,
                                      &nullCatR)) {
                    ++rep.renormStats.missingDepthChecked;
                    rep.renormStats.missingDepthDiffVsBilMax = std::max(
                        rep.renormStats.missingDepthDiffVsBilMax,
                        std::max({std::fabs(colourNullR.x - colourL0Bil.x),
                                  std::fabs(colourNullR.y - colourL0Bil.y),
                                  std::fabs(colourNullR.z - colourL0Bil.z)}));
                }
                Vec3 colourDimR;
                RenormCat dimCatR = RenormCat::NotL0;
                if (sampleRenormProbe(base.image, projected.u, projected.v, view.depthMap,
                                      1, 1, colourDimR, &dimCatR)) {
                    ++rep.renormStats.dimMismatchChecked;
                    rep.renormStats.dimMismatchDiffVsBilMax = std::max(
                        rep.renormStats.dimMismatchDiffVsBilMax,
                        std::max({std::fabs(colourDimR.x - colourL0Bil.x),
                                  std::fabs(colourDimR.y - colourL0Bil.y),
                                  std::fabs(colourDimR.z - colourL0Bil.z)}));
                }
            }
'''
    rep("            if (!l0BilOk) ++rep.l0Failures;\n",
        renorm_record + "            if (!l0BilOk) ++rep.l0Failures;\n",
        name="renorm_record_insert")
    rep("            if (l0FpOk) colourL0Fp = colourL0Fp * view.exposureScale;\n",
        "            if (l0FpOk) colourL0Fp = colourL0Fp * view.exposureScale;\n"
        "            if (l0RenormOk) colourL0Renorm = colourL0Renorm * view.exposureScale;\n",
        name="renorm_exposure")
    rep("            const Vec3 colourL0 = kConnKernel ? colourL0Conn\n"
        "                                  : kFpKernel   ? colourL0Fp\n"
        "                                                : colourL0Bil;\n"
        "            const bool l0ok = kConnKernel ? l0ConnOk\n"
        "                              : kFpKernel   ? l0FpOk\n"
        "                                            : l0BilOk;",
        "            const Vec3 colourL0 = kRenormKernel ? colourL0Renorm : colourL0Bil;\n"
        "            const bool l0ok = kRenormKernel ? l0RenormOk : l0BilOk;",
        name="colourL0_select")
    rep("            rep.viewConnCat[vi * count + t] = static_cast<std::uint8_t>(connCat);\n",
        "            if (l0RenormOk) {\n"
        "                float* s = &rep.viewSamplesL0Renorm[(vi * count + t) * 3];\n"
        "                s[0] = static_cast<float>(colourL0Renorm.x);\n"
        "                s[1] = static_cast<float>(colourL0Renorm.y);\n"
        "                s[2] = static_cast<float>(colourL0Renorm.z);\n"
        "            }\n"
        "            rep.viewRenormCat[vi * count + t] = static_cast<std::uint8_t>(renormCat);\n"
        "            rep.viewRenormValidMask[vi * count + t] = renormInfo.validMask;\n"
        "            rep.viewRenormPositiveMask[vi * count + t] = renormInfo.positiveMask;\n"
        "            rep.viewWeight[vi * count + t] = static_cast<float>(weight);\n"
        "            rep.viewConnCat[vi * count + t] = static_cast<std::uint8_t>(connCat);\n",
        name="renorm_store")

    # Native accepted-mask / normalized-weight capture after the blend.
    rep("        rep.blend.sampleCount[t] =\n"
        "            static_cast<std::uint8_t>(std::min<std::size_t>(accepted.size(), 255));\n",
        "        rep.blend.sampleCount[t] =\n"
        "            static_cast<std::uint8_t>(std::min<std::size_t>(accepted.size(), 255));\n"
        "        // W87 native selection capture: stage code + normalized\n"
        "        // contribution weight per candidate (anchor/contributor/\n"
        "        // disagreement-rejected/cap-dropped), from the same\n"
        "        // best/disagreement/cap replay that produced the blend.\n"
        "        for (const auto& c : cands) {\n"
        "            std::uint8_t code = 3;\n"
        "            double normW = 0.0;\n"
        "            if (c.view == best.view) {\n"
        "                code = 1;\n"
        "            } else {\n"
        "                bool inAccepted = false;\n"
        "                for (const auto& a : accepted) {\n"
        "                    if (a.view == c.view) { inAccepted = true; break; }\n"
        "                }\n"
        "                if (inAccepted) {\n"
        "                    code = 2;\n"
        "                } else if (std::fabs(linearLuminance(c.colour) - bestLum) <=\n"
        "                           options.colourTolerance) {\n"
        "                    code = 4;\n"
        "                }\n"
        "            }\n"
        "            if ((code == 1 || code == 2) && weightSum > 0.0) normW = c.weight / weightSum;\n"
        "            rep.viewAccepted[c.view * count + t] = code;\n"
        "            rep.viewNormWeight[c.view * count + t] = static_cast<float>(normW);\n"
        "        }\n",
        name="accepted_capture")

    # Renorm controls before BakeOptions.
    rep("    BakeOptions prodBakeOptions; // production defaults (gutterDilation set below)\n",
        RENORM_CONTROLS + "    BakeOptions prodBakeOptions; // production defaults (gutterDilation set below)\n",
        name="renorm_controls_insert")

    # Integrated sine source in addition to point.
    rep("        for (int source = 0; source < 1; ++source) { // W87: point source only (frozen)\n",
        "        for (int source = 0; source < (pattern == 0 ? 2 : 1); ++source) { // W87: point all patterns + integrated sine\n",
        name="integrated_source")

    # Texbin writes.
    rep('            writeVector(texDir / (prefix + "_viewl0fp.f32"), rep.viewSamplesL0Fp);\n',
        '            writeVector(texDir / (prefix + "_viewl0fp.f32"), rep.viewSamplesL0Fp);\n'
        '            writeVector(texDir / (prefix + "_viewl0renorm.f32"), rep.viewSamplesL0Renorm);\n'
        '            writeVector(texDir / (prefix + "_viewrenormcat.u8"), rep.viewRenormCat);\n'
        '            writeVector(texDir / (prefix + "_viewrenormvalidmask.u8"), rep.viewRenormValidMask);\n'
        '            writeVector(texDir / (prefix + "_viewrenormpositivemask.u8"), rep.viewRenormPositiveMask);\n'
        '            writeVector(texDir / (prefix + "_viewweight.f32"), rep.viewWeight);\n'
        '            writeVector(texDir / (prefix + "_viewaccepted.u8"), rep.viewAccepted);\n'
        '            writeVector(texDir / (prefix + "_viewnormweight.f32"), rep.viewNormWeight);\n',
        name="texbin_writes")

    # Renorm JSON (stats + controls) before metrics.
    renorm_json = (
        '            json << ",\\"renorm\\":{\\"l0Candidates\\":" << rep.renormStats.l0\n'
        '                 << ",\\"partial\\":" << rep.renormStats.partial\n'
        '                 << ",\\"allValid\\":" << rep.renormStats.allValid\n'
        '                 << ",\\"zeroSupport\\":" << rep.renormStats.zeroSupport\n'
        '                 << ",\\"missingDepth\\":" << rep.renormStats.missingDepth\n'
        '                 << ",\\"dimMismatch\\":" << rep.renormStats.dimMismatch\n'
        '                 << ",\\"badInput\\":" << rep.renormStats.badInput\n'
        '                 << ",\\"fallbackDiffVsBilMax\\":" << num(rep.renormStats.fallbackDiffVsBilMax)\n'
        '                 << ",\\"missingDepthChecked\\":" << rep.renormStats.missingDepthChecked\n'
        '                 << ",\\"missingDepthDiffVsBilMax\\":" << num(rep.renormStats.missingDepthDiffVsBilMax)\n'
        '                 << ",\\"dimMismatchChecked\\":" << rep.renormStats.dimMismatchChecked\n'
        '                 << ",\\"dimMismatchDiffVsBilMax\\":" << num(rep.renormStats.dimMismatchDiffVsBilMax)\n'
        '                 << ",\\"partialDiffBilNonzero\\":" << rep.renormStats.partialDiffBilNonzero\n'
        '                 << ",\\"partialDiffBilMax\\":" << num(rep.renormStats.partialDiffBilMax) << "}";\n'
        '            json << ",\\"renormControls\\":{"\n'
        '                 << "\\"allValid\\":{\\"cat\\":" << static_cast<int>(rnCtlAllValid.cat) << ",\\"ok\\":" << (rnCtlAllValid.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlAllValid.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlAllValid.diffVsExpected) << "},"\n'
        '                 << "\\"partial\\":{\\"cat\\":" << static_cast<int>(rnCtlPartial.cat) << ",\\"ok\\":" << (rnCtlPartial.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlPartial.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlPartial.diffVsExpected) << "},"\n'
        '                 << "\\"zeroSupport\\":{\\"cat\\":" << static_cast<int>(rnCtlZeroSupport.cat) << ",\\"ok\\":" << (rnCtlZeroSupport.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlZeroSupport.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlZeroSupport.diffVsExpected) << "},"\n'
        '                 << "\\"missingDepth\\":{\\"cat\\":" << static_cast<int>(rnCtlMissingDepth.cat) << ",\\"ok\\":" << (rnCtlMissingDepth.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlMissingDepth.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlMissingDepth.diffVsExpected) << "},"\n'
        '                 << "\\"dimMismatch\\":{\\"cat\\":" << static_cast<int>(rnCtlDimMismatch.cat) << ",\\"ok\\":" << (rnCtlDimMismatch.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlDimMismatch.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlDimMismatch.diffVsExpected) << "},"\n'
        '                 << "\\"zeroWeightInvalid\\":{\\"cat\\":" << static_cast<int>(rnCtlZeroWeightInvalid.cat) << ",\\"ok\\":" << (rnCtlZeroWeightInvalid.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlZeroWeightInvalid.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlZeroWeightInvalid.diffVsExpected) << "},"\n'
        '                 << "\\"badDepthPartial\\":{\\"cat\\":" << static_cast<int>(rnCtlBadDepthPartial.cat) << ",\\"ok\\":" << (rnCtlBadDepthPartial.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlBadDepthPartial.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlBadDepthPartial.diffVsExpected) << "},"\n'
        '                 << "\\"oneValidLeft\\":{\\"cat\\":" << static_cast<int>(rnCtlOneValidLeft.cat) << ",\\"ok\\":" << (rnCtlOneValidLeft.ok ? "true" : "false") << ",\\"diffVsBil\\":" << num(rnCtlOneValidLeft.diffVsBil) << ",\\"diffVsExpected\\":" << num(rnCtlOneValidLeft.diffVsExpected) << "}}";\n'
    )
    rep('            json << ",\\"metrics\\":{\\"coverage\\":" << num(metrics.coverage)\n',
        renorm_json + '            json << ",\\"metrics\\":{\\"coverage\\":" << num(metrics.coverage)\n',
        name="renorm_json")

    if "kRenormKernel" not in text or "sampleRenormProbe" not in text:
        print("ABORT w87_make_probe: renorm symbols missing after patch")
        return 2
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"[w87_make_probe] wrote {out.as_posix()} bytes={out.stat().st_size} "
          f"src_bytes={src.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
