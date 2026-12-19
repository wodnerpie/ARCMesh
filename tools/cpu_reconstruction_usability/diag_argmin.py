#!/usr/bin/env python3
"""Which scorer's argmin over depth planes recovers true depth?

For sampled interior pixels, compute ZNCC cost curves over the binary's
64 inverse-depth planes under several scorers, report argmin depth error
and the effect of rejecting pixels whose best cost is too high.
Evaluation only (analytic sphere truth); never feeds reconstruction.
"""
import argparse, math
from pathlib import Path
import numpy as np
from diag_truecost import load_capture, pose, true_depths, bilinear, down2


def zncc_cost(refc, refv, P, ok):
    Pc = P - P.mean(1, keepdims=True)
    pv = np.sqrt((Pc**2).sum(1))
    good = ok & (pv > 1e-9)
    ncc = np.where(good, (refc*Pc).sum(1)/np.maximum(refv*pv, 1e-12), np.nan)
    return 1.0 - ncc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture"); ap.add_argument("--scale", type=float, default=0.25)
    ap.add_argument("--patch", type=int, default=2); ap.add_argument("--planes", type=int, default=64)
    ap.add_argument("--dmin", type=float, default=1.65); ap.add_argument("--dmax", type=float, default=4.35)
    ap.add_argument("--step", type=int, default=2)
    args = ap.parse_args()
    cap = Path(args.capture); cam, views = load_capture(cap)
    s = args.scale; r = args.patch
    for v in views:
        img = v["img"]
        if s == 0.25: img = down2(down2(img))
        elif s == 0.5: img = down2(img)
        v["img_s"] = img
    W,H = views[0]["img_s"].shape[1], views[0]["img_s"].shape[0]
    fx,fy = cam["fx"]*s, cam["fy"]*s; cx,cy = cam["cx"]*s-0.5, cam["cy"]*s-0.5
    rho = np.linspace(1/args.dmax, 1/args.dmin, args.planes)[::-1]  # ascending depth? linspace dmax->...
    planes = 1.0/np.linspace(1/args.dmin, 1/args.dmax, args.planes)[::-1][::-1]  # placeholder overwritten below
    # binary: uniform inverse depth, depths ascending min->max
    inv = 1/args.dmin + (1/args.dmax-1/args.dmin)*np.arange(args.planes)/(args.planes-1)
    planes = 1.0/inv
    scales_used = s
    # methods: dict name -> list of (err, bestcost)
    methods = ["trans2","front2","tanOracle2","trans7mean","front7mean","front7best3","tanOracle7best3","trans2vis","front2vis","tanOracle2vis","tanOracle7visbest3"]
    res = {m: [] for m in methods}
    costs_true = {m: [] for m in methods}
    mode = "internal"
    cens = [-pose(v,mode)[0].T@pose(v,mode)[1] for v in views]
    for ri, rv in enumerate(views):
        order = sorted(range(len(views)), key=lambda j: (float(np.linalg.norm(cens[j]-cens[ri])), j))
        order = [j for j in order if j != ri]
        srcs2 = [views[j] for j in order[:2]]
        srcs7 = [views[j] for j in order[:7]]
        td, intr, C = true_depths(cam, rv, mode, W, H, s)
        depth = td.reshape(H,W)
        cand = [(x,y) for y in range(r,H-r,args.step) for x in range(r,W-r,args.step) if np.isfinite(depth[y,x])]
        if not cand: continue
        cand = np.array(cand)
        refpatch = np.stack([rv["img_s"][y-r:y+r+1, x-r:x+r+1] for x,y in cand]).reshape(len(cand),-1)
        refc = refpatch - refpatch.mean(1,keepdims=True); refv = np.sqrt((refc**2).sum(1))
        keep = refv > 1e-6; cand, refc, refv = cand[keep], refc[keep], refv[keep]
        N = len(cand)
        true_d = depth[cand[:,1],cand[:,0]]
        # true world points & normals (unit sphere)
        uu,vv = np.meshgrid(np.arange(W,dtype=np.float64),np.arange(H,dtype=np.float64))
        raycam_all = np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu)],axis=-1)
        Rr,tr,_ = pose(rv,mode)
        ccand = raycam_all[cand[:,1],cand[:,0]]*true_d[:,None]
        wp_true = (ccand-tr)@Rr
        nworld = wp_true/np.linalg.norm(wp_true,axis=1,keepdims=True)
        ncam0 = nworld@Rr.T
        sgn = np.sign(np.einsum("ij,ij->i",ncam0,ccand)); sgn[sgn==0]=1
        ncam = ncam0*sgn[:,None]
        dplane_true = np.einsum("ij,ij->i",ncam,ccand)  # tangent plane offset (signed with flipped normal)

        offs = [(dx,dy) for dy in range(-r,r+1) for dx in range(-r,r+1)]
        # precompute offset rays (ref cam, z=1)
        ox = cand[:,0][:,None] + np.array([o[0] for o in offs])[None,:]
        oy = cand[:,1][:,None] + np.array([o[1] for o in offs])[None,:]
        oray = np.stack([(ox-cx)/fx,(oy-cy)/fy,np.ones_like(ox)],axis=-1)  # N,PS,3

        def src_costs(src_list, kind, dep):
            """dep: scalar plane depth. Returns N x nsrc costs."""
            out = []
            for src in src_list:
                Rs,ts,_ = pose(src,mode)
                if kind == "trans":
                    wp = (np.array([ (raycam_all[cand[:,1],cand[:,0]]*dep - tr)@Rr ])[0])
                    spos = wp@Rs.T+ts
                    with np.errstate(divide="ignore",invalid="ignore"):
                        su = fx*spos[:,0]/spos[:,2]+cx; sv = fy*spos[:,1]/spos[:,2]+cy
                    P=[]; ok=np.ones(N,bool)
                    for k,(dx,dy) in enumerate(offs):
                        val,o = bilinear(src["img_s"], su+dx, sv+dy); P.append(val); ok &= o
                    P=np.stack(P,1)
                elif kind == "front":
                    ocam = oray*dep  # z=dep plane
                    ow = (ocam-tr)@Rr
                    osc = ow@Rs.T+ts
                    with np.errstate(divide="ignore",invalid="ignore"):
                        ou = fx*osc[:,:,0]/osc[:,:,2]+cx; ov = fy*osc[:,:,1]/osc[:,:,2]+cy
                    P = np.empty((N,len(offs))); ok=np.ones(N,bool)
                    for k in range(len(offs)):
                        val,o = bilinear(src["img_s"], ou[:,k], ov[:,k]); P[:,k]=val; ok &= o & (osc[:,k,2]>0)
                elif kind == "tan":
                    # plane through candidate point at depth dep along centre ray, normal=ncam(true)
                    cc = raycam_all[cand[:,1],cand[:,0]]*dep
                    dpl = np.einsum("ij,ij->i",ncam,cc)
                    den = (oray*ncam[:,None,:]).sum(axis=-1)
                    with np.errstate(divide="ignore",invalid="ignore"):
                        offd = dpl[:,None]/den
                    ocam = oray*offd[:,:,None]
                    ow = (ocam-tr)@Rr
                    osc = ow@Rs.T+ts
                    with np.errstate(divide="ignore",invalid="ignore"):
                        ou = fx*osc[:,:,0]/osc[:,:,2]+cx; ov = fy*osc[:,:,1]/osc[:,:,2]+cy
                    P = np.empty((N,len(offs))); ok=np.ones(N,bool)
                    for k in range(len(offs)):
                        val,o = bilinear(src["img_s"], ou[:,k], ov[:,k]); P[:,k]=val; ok &= o & (osc[:,k,2]>0)
                out.append(zncc_cost(refc,refv,P,ok))
            return np.stack(out,1)  # N x nsrc

        def agg(C, how):
            if how=="mean": return np.nanmean(C,axis=1)
            if how=="best3":
                Cs = np.sort(C,axis=1); return np.nanmean(Cs[:,:3],axis=1)
            raise ValueError(how)

        # oracle visibility of the TRUE point in each source (diagnostic upper bound)
        def vis_of(src_list):
            cols=[]
            for src in src_list:
                Rs,ts,_ = pose(src,mode); Csrc = -Rs.T@ts
                cols.append(np.einsum("ij,ij->i", wp_true, Csrc-wp_true) > 0)
            return np.stack(cols,1)
        V2 = vis_of(srcs2); V7 = vis_of(srcs7)
        def aggvis(C, V, how="mean"):
            C = np.where(V, C, np.nan)
            if how=="mean": return np.nanmean(C,axis=1)
            Cs = np.sort(C,axis=1); 
            with np.errstate(all="ignore"):
                return np.nanmean(Cs[:,:3],axis=1)
        curves = {m: np.full((N,args.planes), np.nan) for m in methods}
        for pi,dep in enumerate(planes):
            c2t = src_costs(srcs2,"trans",dep); curves["trans2"][:,pi] = agg(c2t,"mean"); curves["trans2vis"][:,pi]=aggvis(c2t,V2)
            c2f = src_costs(srcs2,"front",dep); curves["front2"][:,pi] = agg(c2f,"mean"); curves["front2vis"][:,pi]=aggvis(c2f,V2)
            c2tan = src_costs(srcs2,"tan",dep); curves["tanOracle2"][:,pi] = agg(c2tan,"mean"); curves["tanOracle2vis"][:,pi]=aggvis(c2tan,V2)
            c7t = src_costs(srcs7,"trans",dep); curves["trans7mean"][:,pi]=agg(c7t,"mean")
            c7f = src_costs(srcs7,"front",dep); curves["front7mean"][:,pi]=agg(c7f,"mean"); curves["front7best3"][:,pi]=agg(c7f,"best3")
            c7tan = src_costs(srcs7,"tan",dep); curves["tanOracle7best3"][:,pi]=agg(c7tan,"best3"); curves["tanOracle7visbest3"][:,pi]=aggvis(c7tan,V7,"best3")
        for m in methods:
            C = curves[m]
            has = np.isfinite(C).any(axis=1)
            bi = np.zeros(N,int); bc = np.full(N,np.nan)
            if has.any():
                bi_h = np.nanargmin(C[has],axis=1); bi[has]=bi_h; bc[has]=C[has][np.arange(int(has.sum())),bi_h]
            err = np.where(has, planes[bi]-true_d, np.inf)
            res[m].append(np.stack([err,bc],1))
        print(f"ref {rv['id']}: sources2={[v['id'] for v in srcs2]} N={N}")
    print(f"\n{capture if False else cap} scale={s} patch={r} planes={args.planes} range=[{args.dmin},{args.dmax}]")
    for m in methods:
        a = np.concatenate(res[m]); err=np.abs(a[:,0]); bc=a[:,1]
        finite = np.isfinite(bc)
        print(f"{m:16s} frac<=0.1={np.mean(err[finite]<=0.1):.3f} med|err|={np.median(err[finite]):.3f} "
              f"bestcost med={np.median(bc[finite]):.3f}")
        for thr in (0.3,0.5,0.7):
            sel = finite & (bc<=thr)
            if sel.sum():
                print(f"    cost<={thr}: retained={sel.mean():.3f} frac<=0.1={np.mean(err[sel]<=0.1):.3f} med|err|={np.median(err[sel]):.3f}")

if __name__=="__main__":
    main()
