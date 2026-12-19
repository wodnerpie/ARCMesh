#!/usr/bin/env python3
"""Realistic first-pass occlusion experiment (evaluation only).

Question: wiring first-pass depth maps into the sweep's occlusion test
(the prior workstream's recommended next action) — how much of the
oracle-visibility gain survives when the occlusion maps are the
first-pass sweep's own estimates, at the flagship 8-view geometry?

Pass 1 (no ground truth anywhere in the estimator): fronto-warped
ZNCC argmin over 64 inverse-depth planes, 2 nearest sources, mean
aggregation — the shipped scorer. Pass 2 variants re-score with
(a) no occlusion, (b) occlusion from pass-1 maps (all valid pixels),
(c) occlusion from confident pass-1 pixels only (best cost <= thr),
(d) 7 sources with best-k aggregation, with/without (c),
(e) oracle visibility (upper bound, ground truth used only to label
the bound), and a median-filtered depth variant. Ground truth is
used for evaluation and for the labelled oracle bound only.
Usage: diag_occlusion.py <capture> [--scale 0.25] [--patch 2] [--step 2]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cpu_reconstruction_usability"))
from diag_truecost import load_capture, pose, true_depths, bilinear, down2  # noqa: E402

D_MIN, D_MAX, PLANES = 1.65, 4.35, 64
OCC_MARGIN = 0.02


def zncc_cost(refc, refv, P, ok):
    Pc = P - P.mean(1, keepdims=True)
    pv = np.sqrt((Pc ** 2).sum(1))
    good = ok & (pv > 1e-9)
    ncc = np.where(good, (refc * Pc).sum(1) / np.maximum(refv * pv, 1e-12), np.nan)
    return 1.0 - ncc


class Rig:
    def __init__(self, cap: Path, scale, patch):
        self.cam, self.views = load_capture(cap)
        self.s, self.r = scale, patch
        for v in self.views:
            img = v["img"]
            if scale == 0.25:
                img = down2(down2(img))
            elif scale == 0.5:
                img = down2(img)
            v["img_s"] = img
        self.W, self.H = self.views[0]["img_s"].shape[1], self.views[0]["img_s"].shape[0]
        self.fx, self.fy = self.cam["fx"] * scale, self.cam["fy"] * scale
        self.cx, self.cy = self.cam["cx"] * scale - 0.5, self.cam["cy"] * scale - 0.5
        self.cens = [-pose(v, "internal")[0].T @ pose(v, "internal")[1] for v in self.views]
        self.mode = "internal"
        uu, vv = np.meshgrid(np.arange(self.W, dtype=np.float64),
                             np.arange(self.H, dtype=np.float64))
        self.raycam_all = np.stack([(uu - self.cx) / self.fx, (vv - self.cy) / self.fy,
                                    np.ones_like(uu)], axis=-1)
        inv = 1 / D_MIN + (1 / D_MAX - 1 / D_MIN) * np.arange(PLANES) / (PLANES - 1)
        self.planes = 1.0 / inv
        self.offs = [(dx, dy) for dy in range(-patch, patch + 1) for dx in range(-patch, patch + 1)]

    def order(self, ri):
        o = sorted(range(len(self.views)),
                   key=lambda j: (float(np.linalg.norm(self.cens[j] - self.cens[ri])), j))
        return [j for j in o if j != ri]

    def front_costs(self, ri, cand, dep, src_idx):
        """NxS fronto-warped ZNCC costs at plane depth dep, plus centre projections."""
        rv = self.views[ri]
        Rr, tr, _ = pose(rv, self.mode)
        oray = self.raycam_all[cand[:, 1], cand[:, 0]][:, None, :] * dep
        # offset rays: (N,PS,3) -> world -> per source
        ocam_all = self.raycam_all[cand[:, 1][:, None] + np.array([o[1] for o in self.offs])[None, :],
                                   cand[:, 0][:, None] + np.array([o[0] for o in self.offs])[None, :]] * dep
        ow = (ocam_all - tr) @ Rr
        out, centres = [], []
        for sj in src_idx:
            src = self.views[sj]
            Rs, ts, _ = pose(src, self.mode)
            osc = ow @ Rs.T + ts
            with np.errstate(divide="ignore", invalid="ignore"):
                ou = self.fx * osc[:, :, 0] / osc[:, :, 2] + self.cx
                ov = self.fy * osc[:, :, 1] / osc[:, :, 2] + self.cy
            P = np.empty((len(cand), len(self.offs)))
            ok = np.ones(len(cand), bool)
            for k in range(len(self.offs)):
                val, o = bilinear(src["img_s"], ou[:, k], ov[:, k])
                P[:, k] = val
                ok &= o & (osc[:, k, 2] > 0)
            refpatch = getattr(self, "_refpatch", None)
            out.append(P)
            # centre projection (offset 0,0 is index (r*2+1)*r+r)
            ci = self.r * (2 * self.r + 1) + self.r
            centres.append((ou[:, ci], ov[:, ci], osc[:, ci, 2]))
            out[-1] = (P, ok, ou, ov, osc)
        return out

    def cand_patch(self, ri, cand):
        rv = self.views[ri]
        r = self.r
        refpatch = np.stack([rv["img_s"][y - r:y + r + 1, x - r:x + r + 1]
                             for x, y in cand]).reshape(len(cand), -1)
        refc = refpatch - refpatch.mean(1, keepdims=True)
        refv = np.sqrt((refc ** 2).sum(1))
        return refc, refv


def agg_mean(C):
    with np.errstate(all="ignore"):
        return np.nanmean(C, axis=1)


def agg_bestk(C, k):
    Cs = np.sort(C, axis=1)
    with np.errstate(all="ignore"):
        return np.nanmean(Cs[:, :k], axis=1)


def sample_map(depth_map, valid_map, u, v):
    """Bilinear over valid entries, renormalised (C++ sampleOcclusionDepth)."""
    H, W = depth_map.shape
    ok = np.isfinite(u) & np.isfinite(v)
    u = np.where(ok, u, 0.0)
    v = np.where(ok, v, 0.0)
    x0 = np.clip(np.floor(u), 0, W - 2).astype(int)
    y0 = np.clip(np.floor(v), 0, H - 2).astype(int)
    fx = np.clip(u - x0, 0, 1)
    fy = np.clip(v - y0, 0, 1)
    sum_ = np.zeros(len(u))
    wsum = np.zeros(len(u))
    for dx, dy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                        (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        vals = depth_map[y0 + dy, x0 + dx]
        good = valid_map[y0 + dy, x0 + dx] & (wgt > 0)
        sum_ += np.where(good, wgt * vals, 0.0)
        wsum += np.where(good, wgt, 0.0)
    known = ok & (wsum > 0)
    return np.where(known, sum_ / np.maximum(wsum, 1e-12), np.nan), known


def argmin_curves(rig: Rig, ri, cand, src_idx, occ_maps=None, oracle_vis=None):
    """Returns dict method -> (best_depth, best_cost) arrays for cand pixels."""
    refc, refv = rig.cand_patch(ri, cand)
    N = len(cand)
    methods = ["mean", "best2", "best3", "mean_occ", "best3_occ", "best2_occ",
               "mean_oraclevis", "best3_oraclevis"]
    curves = {m: np.full((N, PLANES), np.nan) for m in methods}
    for pi, dep in enumerate(rig.planes):
        per_src = rig.front_costs(ri, cand, dep, src_idx)
        C = []
        occ_mask = []
        for si, (P, ok, ou, ov, osc) in enumerate(per_src):
            C.append(zncc_cost(refc, refv, P, ok))
            if occ_maps is not None:
                dm, vm = occ_maps[si]
                ci = rig.r * (2 * rig.r + 1) + rig.r
                mz, known = sample_map(dm, vm, ou[:, ci], ov[:, ci])
                hyp_z = osc[:, ci, 2]
                occ_mask.append(known & (mz < hyp_z * (1.0 - OCC_MARGIN)))
        C = np.stack(C, axis=1)  # N x S
        curves["mean"][:, pi] = agg_mean(C)
        curves["best2"][:, pi] = agg_bestk(C, 2)
        curves["best3"][:, pi] = agg_bestk(C, 3)
        if occ_maps is not None:
            Co = C.copy()
            for si in range(C.shape[1]):
                Co[occ_mask[si], si] = np.nan
            curves["mean_occ"][:, pi] = agg_mean(Co)
            curves["best3_occ"][:, pi] = agg_bestk(Co, 3)
            curves["best2_occ"][:, pi] = agg_bestk(Co, 2)
        if oracle_vis is not None:
            Cv = np.where(oracle_vis, C, np.nan)
            curves["mean_oraclevis"][:, pi] = agg_mean(Cv)
            curves["best3_oraclevis"][:, pi] = agg_bestk(Cv, 3)
    out = {}
    for m, C in curves.items():
        has = np.isfinite(C).any(axis=1)
        bi = np.zeros(N, int)
        bc = np.full(N, np.nan)
        if has.any():
            bih = np.nanargmin(C[has], axis=1)
            bi[has] = bih
            bc[has] = C[has][np.arange(int(has.sum())), bih]
        out[m] = (rig.planes[bi], bc, has)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--patch", type=int, default=2)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--nsrc", type=int, default=7)
    args = ap.parse_args()
    rig = Rig(Path(args.capture), args.scale, args.patch)
    W, H, r = rig.W, rig.H, rig.r
    print(f"capture={args.capture} scale={args.scale} patch={args.patch} "
          f"working={W}x{H} views={len(rig.views)} nsrc={args.nsrc}", flush=True)

    # ---- pass 1: shipped scorer (sources=2, mean, no occlusion) ----
    pass1 = []  # per view: (depth_map, cost_map, valid_map) full HxW
    for ri in range(len(rig.views)):
        srcs = rig.order(ri)[:2]
        cand = np.array([(x, y) for y in range(r, H - r) for x in range(r, W - r)])
        res = argmin_curves(rig, ri, cand, srcs)
        dep, cost, has = res["mean"]
        dm = np.full((H, W), np.nan)
        cm = np.full((H, W), np.nan)
        vm = np.zeros((H, W), bool)
        refc, refv = rig.cand_patch(ri, cand)
        flat_ok = refv > 1e-6
        sel = cand[flat_ok]
        dm[sel[:, 1], sel[:, 0]] = dep[flat_ok]
        cm[sel[:, 1], sel[:, 0]] = cost[flat_ok]
        vm[sel[:, 1], sel[:, 0]] = has[flat_ok]
        pass1.append((dm, cm, vm))
        print(f"pass1 ref {rig.views[ri]['id']}: done", flush=True)

    def occ_for(ri, src_idx, conf_thr):
        maps = []
        for sj in src_idx:
            dm, cm, vm = pass1[sj]
            v = vm & np.isfinite(cm) & (cm <= conf_thr)
            maps.append((dm, v))
        return maps

    # ---- pass 2 on sampled in-silhouette pixels ----
    collected = {}
    for ri, rv in enumerate(rig.views):
        td, intr, _C = true_depths(rig.cam, rv, rig.mode, W, H, args.scale)
        depth_true = td.reshape(H, W)
        cand = np.array([(x, y) for y in range(r, H - r, args.step)
                         for x in range(r, W - r, args.step)
                         if np.isfinite(depth_true[y, x])])
        refc, refv = rig.cand_patch(ri, cand)
        keep = refv > 1e-6
        cand = cand[keep]
        true_d = depth_true[cand[:, 1], cand[:, 0]]
        Rr, tr, _ = pose(rv, rig.mode)
        ccand = rig.raycam_all[cand[:, 1], cand[:, 0]] * true_d[:, None]
        wp_true = (ccand - tr) @ Rr
        srcs7 = rig.order(ri)[:args.nsrc]
        vis7 = np.stack([np.einsum("ij,ij->i", wp_true, rig.cens[sj] - wp_true) > 0
                         for sj in srcs7], axis=1)
        variants = {
            "src2_none": (srcs7[:2], None, None),
            "src7_none": (srcs7, None, None),
            "src7_occ_all": (srcs7, occ_for(ri, srcs7, np.inf), None),
            "src7_occ_c03": (srcs7, occ_for(ri, srcs7, 0.3), None),
            "src7_occ_c05": (srcs7, occ_for(ri, srcs7, 0.5), None),
            "src2_occ_c03": (srcs7[:2], occ_for(ri, srcs7[:2], 0.3), None),
            "src7_oracle": (srcs7, None, vis7),
        }
        for vname, (sidx, occ, ovis) in variants.items():
            res = argmin_curves(rig, ri, cand, sidx, occ_maps=occ, oracle_vis=ovis)
            for mname, (dep, cost, has) in res.items():
                key = f"{vname}:{mname}"
                err = np.where(has, dep - true_d, np.nan)
                collected.setdefault(key, []).append(np.stack([err, cost], axis=1))
        print(f"pass2 ref {rv['id']}: done (N={len(cand)})", flush=True)

    print(f"\n{'variant:method':34s} {'frac<=0.1':>10s} {'med':>8s} {'ret@0.3':>9s} {'frac<=0.1@0.3':>14s}")
    rows = []
    for key in sorted(collected):
        a = np.concatenate(collected[key])
        err, bc = np.abs(a[:, 0]), a[:, 1]
        fin = np.isfinite(bc)
        if not fin.any():
            continue
        sel = fin & (bc <= 0.3)
        rows.append((key, float(np.mean(err[fin] <= 0.1)), float(np.median(err[fin])),
                     float(sel.mean()), float(np.mean(err[sel] <= 0.1)) if sel.any() else float("nan")))
    for key, f1, med, ret, f3 in rows:
        print(f"{key:34s} {f1:10.3f} {med:8.3f} {ret:9.3f} {f3:14.3f}")


if __name__ == "__main__":
    main()
