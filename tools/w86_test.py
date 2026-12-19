#!/usr/bin/env python3
"""W86 synthetic validation: tiny hand-checkable arrays only.

Covers weight-fit recovery (1/2/3 accepted views, perturbed and
anchor-not-max targets), disagreement boundary and passer sets,
cap enumeration with unique-fit recovery, the exact
net = M2 + O2 + 2X decomposition on a cancellation hand case,
stage-partition conservation, trim ties, bilinear tap slots /
weights and support classification, seam-gain recovery, sRGB8
forward/inverse values and round-trip, and zero-denominator guards.
Run: python tools/w86_test.py  (exit 0 = all pass)
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w86_analyze as A  # noqa: E402


def test_fit_recovery():
    cols3 = [(0.10, 0.20, 0.30), (0.70, 0.10, 0.40), (0.30, 0.80, 0.20)]
    wn_true = [0.5, 0.3, 0.2]
    target = tuple(sum(w * c[k] for w, c in zip(wn_true, cols3)) for k in range(3))
    fit = A.fit_weights(cols3, target)
    assert fit["residual"] < 1e-12, fit
    assert np.allclose(fit["wn"], wn_true, atol=1e-9), fit
    assert A.fit_passes(fit) and not fit["weak"], fit
    # m = 2 and m = 1 exact recovery.
    cols2 = cols3[:2]
    tgt2 = tuple(0.65 * cols2[0][k] + 0.35 * cols2[1][k] for k in range(3))
    fit2 = A.fit_weights(cols2, tgt2)
    assert A.fit_passes(fit2) and np.allclose(fit2["wn"], [0.65, 0.35], atol=1e-9), fit2
    fit1 = A.fit_weights([cols3[0]], cols3[0])
    assert A.fit_passes(fit1) and fit1["wn"] == [1.0] and fit1["residual"] == 0.0, fit1
    # Perturbed target: residual above the frozen tolerance -> fail.
    bad = list(target); bad[0] += 1e-3
    fitb = A.fit_weights(cols3, bad)
    assert fitb["residual"] > A.FIT_TOL and not A.fit_passes(fitb), fitb
    # Anchor not maximal -> fail.
    tgt_notmax = tuple(0.2 * cols2[0][k] + 0.8 * cols2[1][k] for k in range(3))
    fitn = A.fit_weights(cols2, tgt_notmax)
    assert fitn["residual"] < 1e-12 and not A.fit_passes(fitn), fitn
    # Identical colours: weakly identified.
    fitw = A.fit_weights([(0.5, 0.5, 0.5), (0.5, 0.5, 0.5)], (0.5, 0.5, 0.5))
    assert fitw["weak"], fitw
    # Clipping tiny negatives.
    clipped = A.clip_renormalise([-0.1, 0.6, 0.5])
    assert np.allclose(clipped, [0.0, 0.6 / 1.1, 0.5 / 1.1]), clipped
    print("PASS fit_recovery")


def test_disagreement_boundary():
    best_col = np.array([0.0, 0.0, 0.0])
    edge_col = np.array([A.COLOUR_TOLERANCE / 0.2126, 0.0, 0.0])
    over_col = np.array([A.COLOUR_TOLERANCE / 0.2126 * 1.000001, 0.0, 0.0])
    lums = {0: float(A.luminance(best_col)),
            1: float(A.luminance(edge_col)),
            2: float(A.luminance(over_col)),
            3: float(A.luminance(np.array([0.05, 0.05, 0.05])))}
    assert abs(lums[1] - A.COLOUR_TOLERANCE) < 1e-12, lums
    got = A.passer_views([0, 1, 2, 3], lums, 0)
    assert got == [0, 1, 3], got  # boundary kept (<=), over-tolerance dropped
    print("PASS disagreement_boundary")


def test_cap_unique_recovery():
    cols = {0: (0.10, 0.20, 0.30), 1: (0.90, 0.15, 0.25), 2: (0.20, 0.85, 0.30),
            3: (0.35, 0.30, 0.95), 4: (0.75, 0.70, 0.10)}
    true_a = [0, 2, 4]
    wn_true = [0.5, 0.3, 0.2]
    target = tuple(sum(w * cols[v][k] for w, v in zip(wn_true, true_a))
                   for k in range(3))
    passers = [0, 1, 2, 3, 4]
    combos = list(itertools.combinations(passers[1:], 2))
    assert len(combos) == 6  # C(4,2)
    passing = []
    for combo in combos:
        a_set = [0] + list(combo)
        fit = A.fit_weights([cols[v] for v in a_set], target)
        if A.fit_passes(fit):
            passing.append((a_set, fit["wn"]))
    assert len(passing) == 1, passing
    assert passing[0][0] == true_a, passing
    assert np.allclose(passing[0][1], wn_true, atol=1e-9), passing
    print("PASS cap_unique_recovery")


def test_cancellation_decomposition():
    # Accepted residuals r and -r with equal weights: net cancels.
    r = np.array([0.30, -0.10, 0.20])
    wn = [0.5, 0.5]
    vec_m = wn[0] * r          # mandatory view vector contribution
    vec_o = wn[1] * (-r)       # other accepted view
    resid = vec_m + vec_o
    net = float(np.mean(resid ** 2))
    m2 = float(np.mean(vec_m ** 2))
    o2 = float(np.mean(vec_o ** 2))
    x = float(np.mean(vec_m * vec_o))
    gross = float(wn[0] * np.mean(r ** 2) + wn[1] * np.mean(r ** 2))
    assert net == 0.0 and gross > 0, (net, gross)
    assert abs(net - (m2 + o2 + 2 * x)) < 1e-18, (net, m2, o2, x)
    assert m2 > 0 and x < 0, (m2, x)  # cancellation lives in the cross term
    print("PASS cancellation_decomposition")


def test_partition_conservation_and_trim():
    rng = np.random.default_rng(20261212)
    for _trial in range(10):
        n = int(rng.integers(1, 100))
        eb = rng.random(n) * 2.0
        stages = rng.choice(["anchor", "contributor", "disagreementRejected",
                             "capDroppedFitUnique"], size=n)
        table = {}
        for s, e in zip(stages, eb):
            A.add_mass(table, (str(s),), 1, float(e))
        assert sum(v["count"] for v in table.values()) == n
        assert abs(sum(v["ebMass"] for v in table.values())
                   - float(np.sum(eb))) < 1e-12
    # Trim ties: upper value dominates; quantile 0.5 keeps all (<=).
    eb2 = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
    thr = float(np.quantile(eb2, 0.95))
    assert thr == 0.5 and int(np.count_nonzero(eb2 <= thr)) == 6
    assert A.ratio(0.0, 0.0) == float("inf")
    assert A.ratio(1.0, 2.0) == 0.5
    print("PASS partition_conservation_and_trim")


def test_support_classification():
    base = [0] * 16  # anchor component 0 everywhere
    fx, fy = 0.25, 0.5
    clean = A.classify_support(base, 0, fx, fy)
    assert clean["activeClass"] == "clean" and clean["anyClass"] == "clean", clean
    w = clean["activeWeights"]
    assert set(w) == {5, 6, 9, 10} and abs(sum(w.values()) - 1.0) < 1e-15, w
    assert w[5] == 0.375 and w[6] == 0.125 and w[9] == 0.375 and w[10] == 0.125, w
    # Outer-only missing: bilinear active taps clean, slot 0 sentinel.
    outer = list(base); outer[0] = -1
    got = A.classify_support(outer, 0, fx, fy)
    assert got["activeClass"] == "clean" and got["outerMissing"], got
    # Missing active bilinear tap.
    miss = list(base); miss[5] = -1
    assert A.classify_support(miss, 0, fx, fy)["activeClass"] == "missing"
    # Foreign active bilinear tap (component 3).
    fore = list(base); fore[6] = 3
    assert A.classify_support(fore, 0, fx, fy)["activeClass"] == "foreign"
    # Zero-weight foreign tap (fx = 0): clean-active but foreign-any.
    zf = list(base); zf[6] = 3; zf[10] = 3
    got = A.classify_support(zf, 0, 0.0, 0.5)
    assert got["activeClass"] == "clean" and got["anyClass"] == "foreign", got
    # Mixed missing + foreign active taps.
    mixed = list(base); mixed[5] = -1; mixed[6] = 3
    assert A.classify_support(mixed, 0, fx, fy)["activeClass"] == "mixed"
    print("PASS support_classification")


def test_gain_and_srgb():
    repl = np.array([[0.10, 0.20, 0.30], [0.90, 0.40, 0.05], [0.0, 0.0, 0.0]])
    prod = 1.07 * repl
    gain, resid = A.fit_gain(repl, prod)
    assert np.allclose(gain, [1.07, 1.07, 1.0], atol=1e-12), gain
    assert float(np.max(resid)) < 1e-12, resid
    assert int(A.srgb8_forward(np.array([0.0]))[0]) == 0
    assert int(A.srgb8_forward(np.array([1.0]))[0]) == 255
    # Hand value at the segment join (linear branch): 0.0031308*12.92*255 -> 10.
    assert int(A.srgb8_forward(np.array([0.0031308]))[0]) == 10
    # Full 0..255 round-trip of the inverse/forward pair.
    codes = np.arange(256, dtype=np.uint8)
    back = A.srgb8_forward(A.srgb_inverse8(codes))
    assert np.array_equal(back, codes), np.flatnonzero(back != codes)[:5]
    assert float(A.srgb_inverse8(np.array([0], dtype=np.uint8))[0]) == 0.0
    assert abs(float(A.srgb_inverse8(np.array([255], dtype=np.uint8))[0]) - 1.0) < 1e-15
    print("PASS gain_and_srgb")


def main():
    test_fit_recovery()
    test_disagreement_boundary()
    test_cap_unique_recovery()
    test_cancellation_decomposition()
    test_partition_conservation_and_trim()
    test_support_classification()
    test_gain_and_srgb()
    print("ALL W86 TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
