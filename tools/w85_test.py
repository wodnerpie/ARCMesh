#!/usr/bin/env python3
"""W85 synthetic validation: tiny hand-checkable arrays only.

Covers quantile/trim ties, zero-denominator and empty inputs, every
fp category code plus an unknown code, partition conservation with
brute-force bound checks, segment-classifier hand cases, and a
distort/undistort round-trip plus a single-triangle raycast.
Run: python tools/w85_test.py  (exit 0 = all pass)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w85_analyze as A  # noqa: E402


def test_trim_ties():
    # Hand quantile: sorted [0,.1,.2,.3,.4,...,1.0] (11 pts); q95 linear
    # index = 0.95*10 = 9.5 -> thr = (x9+x10)/2 = (0.9+1.0)/2 = 0.95.
    eb = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    thr = float(np.quantile(eb, 0.95))
    assert abs(thr - 0.95) < 1e-15, thr
    keep = eb <= thr
    assert int(np.count_nonzero(keep)) == 10  # only 1.0 trimmed
    # Ties at thr: five values equal to 0.5 dominate; thr=0.5 keeps all.
    eb2 = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0])
    thr2 = float(np.quantile(eb2, 0.95))
    assert thr2 == 0.5
    assert int(np.count_nonzero(eb2 <= thr2)) == 7  # ties kept (<=)
    print("PASS trim_ties")


def test_zero_denom_and_empty():
    assert A.trimmed_ratio(np.zeros(4), np.zeros(4)) == float("inf")
    assert A.trimmed_ratio(np.zeros(0), np.zeros(0)) == float("inf")
    assert A.trimmed_ratio(np.array([2.0]), np.array([1.0])) == 0.5
    print("PASS zero_denom_and_empty")


def test_category_groups():
    expect = {0: "unknown", 1: "accepted", 2: "mandatory", 3: "mandatory",
              4: "mandatory", 5: "mandatory", 6: "barrier",
              7: "uncertain", 8: "mandatory", 99: "unknown"}
    for code, grp in expect.items():
        assert A.group_of(code) == grp, (code, A.group_of(code), grp)
    print("PASS category_groups")


def test_partition_conservation():
    rng = np.random.default_rng(20261212)
    for trial in range(20):
        n = int(rng.integers(1, 200))
        eb = rng.random(n) * 2.0
        ef = rng.random(n) * 2.0
        ecr = rng.random(n) * 2.0
        cats = rng.integers(0, 10, size=n)  # includes unknown-ish 9
        # group counts/masses conserve
        total_b = float(np.sum(eb))
        acc = np.isin(cats, [1])
        mand = np.isin(cats, [2, 3, 4, 5, 8])
        barr = cats == 6
        unc = cats == 7
        unk = ~(acc | mand | barr | unc)
        parts = [float(np.sum(eb[m])) for m in (acc, mand, barr, unc, unk)]
        assert abs(sum(parts) - total_b) < 1e-9 * max(1.0, total_b)
        cnt = sum(int(np.count_nonzero(m)) for m in (acc, mand, barr, unc, unk))
        assert cnt == n
        # LB1/LB2 vs brute-force perfect substitution
        lb1 = float(np.sum(eb[~acc])) / total_b if total_b > 0 else float("inf")
        lb2 = (float(np.sum(eb[mand])) + float(np.sum(eb[unk]))) / total_b \
            if total_b > 0 else float("inf")
        perfect1 = np.where(acc, 0.0, eb)
        perfect2 = np.where(acc | barr | unc, 0.0, eb)
        assert abs(float(np.sum(perfect1)) / total_b - lb1) < 1e-12
        assert abs(float(np.sum(perfect2)) / total_b - lb2) < 1e-12
        # achieved with CR on recoverable set
        sub = np.where(acc | barr | unc, ecr, eb)
        r = float(np.sum(sub)) / total_b if total_b > 0 else float("inf")
        assert np.isfinite(r) and r >= 0
    print("PASS partition_conservation")


def test_classifier_hand_cases():
    # apart=6 anchor band, wpart=8 opposite, bridge=7. Interior = [1:-1].
    cases = [
        ([6, 6, 7, 7, 8], "CONTINUOUS_BRIDGE"),       # via bridge
        ([6, 6, 8, 8, 8], "CROSS_DIRECT"),            # direct transition
        ([6, 6, -1, 8, 8], "CROSS_UNCOVERED"),        # gap interior
        ([6, 6, 9, 8, 8], "CROSS_THIRD"),             # third part 9
        ([6, 6, 6, 6, 8], "CONTINUOUS_NO_BRIDGE_INTERIOR"),  # edge tap
        ([6, 7, 6, 8, 8], "CROSS_DIRECT"),            # bridge then direct
    ]
    for seq, want in cases:
        got = A.classify_segment(seq, 6, 8, 7)
        assert got == want, (seq, got, want)
    # Non-slit (bridge=None): third part crosses; same-part continuous.
    assert A.classify_segment([11, 11, 14, 14], 11, 14, None) == \
        "CONTINUOUS_NO_BRIDGE_INTERIOR"
    assert A.classify_segment([11, 11, 9, 14], 11, 14, None) == "CROSS_THIRD"
    print("PASS classifier_hand_cases")


def test_distort_roundtrip():
    n = np.array([[0.1, -0.2], [0.3, 0.05], [-0.05, 0.4]])
    d = A.distort_np(n, -0.035, 0.004, 0.0002, -0.0003)
    back = A.undistort_np(d, -0.035, 0.004, 0.0002, -0.0003)
    assert float(np.max(np.abs(back - n))) < 1e-9, back
    print("PASS distort_roundtrip")


def test_raycast_single_triangle():
    # Pinhole at origin, R=I (world->cam identity): point (x,y,2)
    # projects to u=fx*x/2+cx. Triangle covers centre pixel, misses corner.
    cam = {"model": 0, "fx": 100.0, "fy": 100.0, "cx": 50.0, "cy": 50.0,
           "k1": 0, "k2": 0, "p1": 0, "p2": 0,
           "rotation": [1, 0, 0, 0, 1, 0, 0, 0, 1],
           "center": [0.0, 0.0, 0.0]}
    pos = np.array([[-1.0, -1.0, 2.0], [1.0, -1.0, 2.0], [0.0, 1.0, 2.0]])
    tris = np.array([[0, 1, 2]])
    # Plane z=2 hits: (50,50)->(0,0) inside; (5,95)->(-0.9,0.9) outside
    # (cross-section at y=0.9 is x in [-0.05,0.05]); (95,95)->(0.9,0.9) outside.
    hits = A.raycast_points(cam, pos, tris,
                            np.array([[50.0, 50.0], [5.0, 95.0], [95.0, 95.0]]))
    assert int(hits[0]) == 0, hits      # (0,0,2) inside triangle
    assert int(hits[1]) == -1, hits     # left of apex misses
    assert int(hits[2]) == -1, hits     # right of apex misses
    # Projected centre of triangle centroid lands inside.
    uv, zz = A.project_points(cam, np.array([[0.0, -1 / 3, 2.0]]))
    assert abs(float(uv[0, 0]) - 50.0) < 1e-12 and zz[0] == 2.0
    hits2 = A.raycast_points(cam, pos, tris, uv)
    assert int(hits2[0]) == 0
    print("PASS raycast_single_triangle")


def main():
    test_trim_ties()
    test_zero_denom_and_empty()
    test_category_groups()
    test_partition_conservation()
    test_classifier_hand_cases()
    test_distort_roundtrip()
    test_raycast_single_triangle()
    print("ALL W85 TESTS PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
