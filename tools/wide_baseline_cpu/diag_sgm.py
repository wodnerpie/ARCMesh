#!/usr/bin/env python3
"""SGM ceiling experiment (evaluation only): does global path-aggregated
smoothness over inverse-depth planes beat PatchMatch propagation on the
8-view flagship geometry? Cost volume = fronto-warped ZNCC, best-k
sources. Ground truth used for evaluation only.
Usage: diag_sgm.py <capture> [--views 1,2,3] [--scale 0.25] [--patch 2]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cpu_reconstruction_usability"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_truecost import true_depths  # noqa: E402
from diag_occlusion import Rig, zncc_cost, agg_bestk, PLANES  # noqa: E402


def cost_volume(rig: Rig, ri, src_idx, bestk):
    W, H, r = rig.W, rig.H, rig.r
    cand = np.array([(x, y) for y in range(H) for x in range(W)
                     if r <= x < W - r and r <= y < H - r])
    refc, refv = rig.cand_patch(ri, cand)
    flat = refv <= 1e-6
    C = np.full((H, W, PLANES), 1.0)
    grid_cost = np.full((len(cand), PLANES), np.nan)
    for pi, dep in enumerate(rig.planes):
        per_src = rig.front_costs(ri, cand, dep, src_idx)
        Cs = []
        for (P, ok, ou, ov, osc) in per_src:
            Cs.append(zncc_cost(refc, refv, P, ok))
        Cs = np.stack(Cs, axis=1)
        grid_cost[:, pi] = agg_bestk(Cs, bestk)
    grid_cost[flat] = 1.0  # untextured: smoothness decides
    grid_cost = np.where(np.isfinite(grid_cost), grid_cost, 2.0)
    C[cand[:, 1], cand[:, 0], :] = grid_cost
    return C, cand


def sgm(C, p1, p2):
    H, W, D = C.shape
    S = np.zeros_like(C)

    def step(prev, cur):
        # prev: (...,D) aggregated previous column; cur: (...,D) cost
        m = prev.min(axis=-1, keepdims=True)
        shifted = prev.copy()
        shifted[..., 1:] = np.minimum(shifted[..., 1:], prev[..., :-1] + p1)
        shifted[..., :-1] = np.minimum(shifted[..., :-1], prev[..., 1:] + p1)
        best = np.minimum(np.minimum(prev, shifted), m + p2)
        return cur + best - m

    # left -> right
    L = np.zeros_like(C)
    for x in range(W):
        L[:, x, :] = C[:, x, :] if x == 0 else step(L[:, x - 1, :], C[:, x, :])
    S += L
    # right -> left
    L = np.zeros_like(C)
    for x in range(W - 1, -1, -1):
        L[:, x, :] = C[:, x, :] if x == W - 1 else step(L[:, x + 1, :], C[:, x, :])
    S += L
    # top -> bottom
    L = np.zeros_like(C)
    for y in range(H):
        L[y, :, :] = C[y, :, :] if y == 0 else step(L[y - 1, :, :], C[y, :, :])
    S += L
    # bottom -> top
    L = np.zeros_like(C)
    for y in range(H - 1, -1, -1):
        L[y, :, :] = C[y, :, :] if y == H - 1 else step(L[y + 1, :, :], C[y, :, :])
    S += L
    return S


def evaluate(depth_est, true_d, mask, label):
    e = np.abs(depth_est[mask] - true_d[mask])
    print(f"    {label:22s} frac<=0.1={np.mean(e <= 0.1):.3f} frac<=0.05={np.mean(e <= 0.05):.3f} med={np.median(e):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--views", default="0,1,2")
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--patch", type=int, default=2)
    ap.add_argument("--nsrc", type=int, default=7)
    ap.add_argument("--bestk", type=int, default=2)
    args = ap.parse_args()
    rig = Rig(Path(args.capture), args.scale, args.patch)
    W, H = rig.W, rig.H
    views = [int(v) for v in args.views.split(",")]
    print(f"capture={args.capture} scale={args.scale} patch={args.patch} views={views} "
          f"nsrc={args.nsrc} bestk={args.bestk}", flush=True)
    agg = {}
    for ri in views:
        srcs = rig.order(ri)[:args.nsrc]
        C, cand = cost_volume(rig, ri, srcs, args.bestk)
        td, _, _ = true_depths(rig.cam, rig.views[ri], "internal", W, H, args.scale)
        true_d = td.reshape(H, W)
        mask = np.isfinite(true_d)
        mask[:args.patch, :] = mask[-args.patch:, :] = False
        mask[:, :args.patch] = mask[:, -args.patch:] = False
        raw_argmin = rig.planes[np.argmin(C, axis=2)]
        print(f"view {rig.views[ri]['id']}:", flush=True)
        evaluate(raw_argmin, true_d, mask, "raw argmin (bestk)")
        agg.setdefault("raw", []).append(np.abs(raw_argmin[mask] - true_d[mask]))
        for (p1, p2) in [(0.02, 0.2), (0.05, 0.5), (0.1, 0.5), (0.1, 1.0), (0.2, 1.0)]:
            S = sgm(C, p1, p2)
            est = rig.planes[np.argmin(S, axis=2)]
            evaluate(est, true_d, mask, f"SGM p1={p1} p2={p2}")
            agg.setdefault(f"sgm{p1}/{p2}", []).append(np.abs(est[mask] - true_d[mask]))
        print(flush=True)
    print("AGGREGATE:")
    for k, v in agg.items():
        e = np.concatenate(v)
        print(f"  {k:12s} frac<=0.1={np.mean(e <= 0.1):.3f} med={np.median(e):.3f}")


if __name__ == "__main__":
    main()
