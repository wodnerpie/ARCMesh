#!/usr/bin/env python3
"""W87 synthetic validation (evaluation only): hand-checkable Python
controls for the renormalized-bilinear support policy, mirroring the
frozen C++ semantics in tools/w87_gen_overlay.py / tools/w87_probe.cpp
exactly (same tap order, weights, categories). Fresh tiny arrays only;
no fixture data is read.

Run: python tools/w87_test.py   (exit 0 = all pass)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAILURES.append(name)


def bilinear(img, u, v):
    """Production sampleBilinear arithmetic (bake.cpp), float64."""
    h = len(img); w = len(img[0])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    if u < -1e-4 or v < -1e-4 or u > w - 1 + 1e-4 or v > h - 1 + 1e-4:
        return None
    u = min(max(u, 0.0), w - 1.0); v = min(max(v, 0.0), h - 1.0)
    x0 = int(math.floor(u)); y0 = int(math.floor(v))
    x1 = min(x0 + 1, w - 1); y1 = min(y0 + 1, h - 1)
    fx = u - x0; fy = v - y0
    out = []
    for c in range(3):
        top = img[y0][x0][c] * (1 - fx) + img[y0][x1][c] * fx
        bot = img[y1][x0][c] * (1 - fx) + img[y1][x1][c] * fx
        out.append(top * (1 - fy) + bot * fy)
    return tuple(out)


def renorm(img, depth, u, v, cam_w=None, cam_h=None):
    """Frozen W87 policy. depth: list of (valid, depth) or None.
    Returns ((r,g,b), category) or (None, category)."""
    h = len(img); w = len(img[0])
    if cam_w is None: cam_w = w
    if cam_h is None: cam_h = h
    if not (math.isfinite(u) and math.isfinite(v)) or u < -1e-4 or v < -1e-4 \
            or u > w - 1 + 1e-4 or v > h - 1 + 1e-4:
        return None, "BadInput"
    cu = min(max(u, 0.0), w - 1.0); cv = min(max(v, 0.0), h - 1.0)
    if depth is None:
        return bilinear(img, cu, cv), "MissingDepthExact"
    if cam_w != w or cam_h != h:
        return bilinear(img, cu, cv), "DimMismatchExact"
    x0 = int(math.floor(cu)); y0 = int(math.floor(cv))
    x1 = min(x0 + 1, w - 1); y1 = min(y0 + 1, h - 1)
    fx = cu - x0; fy = cv - y0
    taps = [(x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)),
            (x0, y1, (1 - fx) * fy), (x1, y1, fx * fy)]
    pos_valid, pos_invalid, wsum = False, False, 0.0
    valids = []
    for (tx, ty, tw) in taps:
        ok, d = depth[ty][tx]
        valid = bool(ok and math.isfinite(d) and d > 0)
        valids.append(valid)
        if tw > 0:
            if valid:
                pos_valid = True; wsum += tw
            else:
                pos_invalid = True
    if not pos_valid:
        return bilinear(img, cu, cv), "ZeroSupportExact"
    if not pos_invalid:
        return bilinear(img, cu, cv), "AllValidExact"
    acc = [0.0, 0.0, 0.0]
    for (tx, ty, tw), valid in zip(taps, valids):
        if tw > 0 and valid:
            for c in range(3):
                acc[c] += tw * img[ty][tx][c]
    return tuple(a / wsum for a in acc), "RenormPartial"


def make_img():
    return [[(0.08 * x + 0.05 * y, 0.30 + 0.06 * x - 0.03 * y,
              0.75 - 0.05 * x + 0.04 * y) for x in range(8)] for y in range(8)]


def make_depth(mutate=None):
    d = [[(True, 5.0) for _ in range(8)] for _ in range(8)]
    if mutate:
        for (x, y, val) in mutate:
            d[y][x] = val
    return d


def close(a, b, tol=1e-12):
    return a is not None and b is not None and all(abs(x - y) <= tol for x, y in zip(a, b))


def main():
    img = make_img()
    bil = bilinear(img, 3.4, 3.6)

    # All valid -> exact bilinear.
    v, c = renorm(img, make_depth(), 3.4, 3.6)
    check("all_valid_exact", c == "AllValidExact" and v == bil, f"{c} {v} vs {bil}")

    # Partial: tap (4,4) invalid; weights .24/.16/.36/.24, valid sum .76.
    v, c = renorm(img, make_depth([(4, 4, (False, 5.0))]), 3.4, 3.6)
    exp = tuple((0.24 * img[3][3][ch] + 0.16 * img[3][4][ch] + 0.36 * img[4][3][ch]) / 0.76
                for ch in range(3))
    check("partial_renorm", c == "RenormPartial" and close(v, exp) and not close(v, bil),
          f"{c} {v} exp {exp}")

    # One valid tap left -> that pixel exactly.
    v, c = renorm(img, make_depth([(4, 3, (False, 5.0)), (3, 4, (False, 5.0)),
                                    (4, 4, (False, 5.0))]), 3.4, 3.6)
    check("one_valid_left", c == "RenormPartial" and close(v, img[3][3]), f"{c} {v}")

    # Zero support -> exact bilinear.
    v, c = renorm(img, make_depth([(3, 3, (False, 5.0)), (4, 3, (False, 5.0)),
                                    (3, 4, (False, 5.0)), (4, 4, (False, 5.0))]), 3.4, 3.6)
    check("zero_support_exact", c == "ZeroSupportExact" and v == bil, f"{c}")

    # NaN / nonpositive depth tap counts invalid -> partial.
    for bad in [(True, float("nan")), (True, 0.0), (True, -1.0), (False, 5.0)]:
        v, c = renorm(img, make_depth([(3, 4, bad)]), 3.4, 3.6)
        check(f"bad_depth_partial_{bad}", c == "RenormPartial", f"{c}")

    # Missing depth / dim mismatch -> exact.
    v, c = renorm(img, None, 3.4, 3.6)
    check("missing_depth_exact", c == "MissingDepthExact" and v == bil, f"{c}")
    v, c = renorm(img, make_depth(), 3.4, 3.6, cam_w=4, cam_h=8)
    check("dim_mismatch_exact", c == "DimMismatchExact" and v == bil, f"{c}")

    # Zero-weight taps invalid only (fx=0 at u=3.0) -> AllValidExact,
    # NOT partial: this is the active-2x2 vs any-tap distinction.
    bil0 = bilinear(img, 3.0, 3.6)
    v, c = renorm(img, make_depth([(4, 3, (False, 5.0)), (4, 4, (False, 5.0))]), 3.0, 3.6)
    check("zero_weight_invalid_exact", c == "AllValidExact" and v == bil0, f"{c} {v} vs {bil0}")

    # Integer sample: single positive tap (weight 1) valid -> exact pixel.
    v, c = renorm(img, make_depth([(4, 3, (False, 5.0)), (3, 4, (False, 5.0)),
                                    (4, 4, (False, 5.0))]), 3.0, 3.0)
    check("integer_sample", c == "AllValidExact" and close(v, img[3][3]), f"{c} {v}")

    # Right-edge clamp: u = 7.0 (x1 == x0, fx = 0): taps (7,*) only positive.
    v, c = renorm(img, make_depth([(6, 3, (False, 5.0))]), 7.0, 3.6)
    check("right_edge_clamp", c == "AllValidExact" and close(v, bilinear(img, 7.0, 3.6)), f"{c} {v}")

    # Out of domain / nonfinite -> None (bilinear fails identically).
    for (uu, vv) in [(-0.5, 3.0), (7.5, 3.0), (float("nan"), 3.0), (3.0, float("inf"))]:
        v, c = renorm(img, make_depth(), uu, vv)
        check(f"out_of_domain_{uu}_{vv}", v is None and bilinear(img, uu, vv) is None, f"{c}")

    # Overlay text guards (frozen policy surface in the generator).
    gen = Path(__file__).resolve().parent / "w87_gen_overlay.py"
    text = gen.read_text(encoding="utf-8")
    check("overlay_no_cubic", "CatmullRom" not in text.split("INSERT_RENORM")[1].split("'''")[1]
          if "INSERT_RENORM" in text else False, "")
    check("overlay_level0_only", "levelIndex == 0" in text, "")
    insert_block = text.split("INSERT_RENORM")[1].split("'''")[1]
    check("overlay_no_winner_ids", "triangleIdMap" not in insert_block, "")

    if FAILURES:
        print(f"W87 TEST FAILURES: {FAILURES}")
        return 1
    print("W87 TEST ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
