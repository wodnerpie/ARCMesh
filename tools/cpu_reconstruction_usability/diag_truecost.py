#!/usr/bin/env python3
"""Diagnostic: photometric agreement at the TRUE depth, under several
conventions, and translated-vs-warped patch ZNCC at the true depth.

Evaluation only: analytic sphere ground truth never feeds a reconstruction.
Usage:
  python diag_truecost.py <capture-dir> [--scale 1.0|0.25] [--patch 2]
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from PIL import Image


def quat_to_R(qw, qx, qy, qz):
    n = math.sqrt(qw*qw+qx*qx+qy*qy+qz*qz); qw,qx,qy,qz = qw/n,qx/n,qy/n,qz/n
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qw*qz), 2*(qx*qz+qw*qy)],
        [2*(qx*qy+qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qw*qx)],
        [2*(qx*qz-qw*qy), 2*(qy*qz+qw*qx), 1-2*(qx*qx+qy*qy)]])


def load_capture(cap: Path):
    camline = [l for l in (cap/"model"/"cameras.txt").read_text().splitlines()
               if l.strip() and not l.startswith("#")][0].split()
    W,H = int(camline[2]), int(camline[3])
    fx,fy,cx,cy = map(float, camline[4:8])
    views = []
    lines = (cap/"model"/"images.txt").read_text().splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].strip() or lines[i].startswith("#"):
            i += 1; continue
        p = lines[i].split()
        vid = int(p[0]); q = list(map(float,p[1:5])); t = np.array(list(map(float,p[5:8])))
        name = p[9]
        img = np.asarray(Image.open(cap/"images"/name).convert("L"), dtype=np.float64)/255.0
        views.append(dict(id=vid, R=quat_to_R(*q), t=t, name=name, img=img))
        i += 2
    return dict(W=W,H=H,fx=fx,fy=fy,cx=cx,cy=cy), views


def centre(v, mode):
    R,t = v["R"], v["t"]
    if mode in ("internal","file"):
        return -R.T@t
    if mode == "transpose":
        return -R@t
    if mode == "negt":
        return R.T@t  # centre for (R,-t): -(R^T)(-t)
    raise ValueError(mode)


def pose(v, mode):
    """Return (Rwc, t, cxoff) mapping world->cam and cx offset under a convention."""
    R,t = v["R"], v["t"]
    if mode == "internal":   # loader: cx-0.5, R,t as world->cam
        return R, t, -0.5
    if mode == "file":       # renderer: cx as written
        return R, t, 0.0
    if mode == "transpose":  # quat/t interpreted as cam->world: world->cam = inverse
        return R.T, -R.T@t, -0.5
    if mode == "negt":       # R as world->cam but t sign flipped
        return R, -t, -0.5
    raise ValueError(mode)


def true_depths(cam, v, mode, W, H, s):
    R,t,off = pose(v, mode)
    fx,fy = cam["fx"]*s, cam["fy"]*s
    cx,cy = (cam["cx"]+off)*s - (0.5*s-0.5 if False else 0.0), (cam["cy"]+off)*s
    # scaledIntrinsics(s*(c+0.5)-0.5) applied to loader intrinsics (file-0.5):
    # internal equivalent: s*((file-0.5)+0.5)-0.5 = s*file-0.5 ; renderer-file at
    # scale s via same half-pixel rule from its own convention: s*(file+0.5)-0.5
    if mode == "internal":
        cx,cy = cam["cx"]*s-0.5, cam["cy"]*s-0.5
    elif mode == "file":
        cx,cy = s*(cam["cx"]+0.5)-0.5, s*(cam["cy"]+0.5)-0.5
    else:
        cx,cy = cam["cx"]*s-0.5, cam["cy"]*s-0.5
    C = -R.T@t if mode != "transpose" else R@t  # cam centre world: for transpose, original (R,t) cam->world translation is centre
    if mode == "transpose":
        C = v["t"]  # t was centre in that interpretation... Rwc=R.T, twc=-R.T@t_orig => C=t_orig
    uu,vv = np.meshgrid(np.arange(W,dtype=np.float64), np.arange(H,dtype=np.float64))
    dirs = np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu)],axis=-1).reshape(-1,3)@R
    oc = np.tile(C,(len(dirs),1))
    a = np.einsum("ij,ij->i",dirs,dirs); b = 2*np.einsum("ij,ij->i",dirs,oc)
    c = np.einsum("ij,ij->i",oc,oc)-1.0
    disc = b*b-4*a*c; hit = disc>=0
    sarr = np.full(len(dirs),np.nan)
    sarr[hit] = (-b[hit]-np.sqrt(disc[hit]))/(2*a[hit])
    sarr[~(sarr>0)] = np.nan
    # camera-z depth = s * (dir_cam z) ; dir_cam z component is 1 before R, ray param s scales
    # cam ray (x,y,1); world dir = R^T? NOTE: world dir = R^T @ camray if R is world->cam.
    return sarr, (fx,fy,cx,cy), C


def bilinear(img, u, v):
    H,W = img.shape
    ok = np.isfinite(u)&np.isfinite(v)&(u>=0)&(v>=0)&(u<=W-1)&(v<=H-1)
    u = np.where(np.isfinite(u), u, 0.0); v = np.where(np.isfinite(v), v, 0.0)
    u0 = np.clip(np.floor(u),0,W-2).astype(int); v0 = np.clip(np.floor(v),0,H-2).astype(int)
    fu = np.clip(u-u0,0,1); fv = np.clip(v-v0,0,1)
    val = (img[v0,u0]*(1-fu)*(1-fv)+img[v0,u0+1]*fu*(1-fv)+
           img[v0+1,u0]*(1-fu)*fv+img[v0+1,u0+1]*fu*fv)
    return np.where(ok,val,np.nan), ok


def down2(img):
    h,w = img.shape; h2,w2 = h//2,w//2
    return img[:2*h2,:2*w2].reshape(h2,2,w2,2).mean(axis=(1,3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture"); ap.add_argument("--scale",type=float,default=1.0)
    ap.add_argument("--patch",type=int,default=2)
    args = ap.parse_args()
    cap = Path(args.capture)
    cam, views = load_capture(cap)
    s = args.scale
    # images at scale
    for v in views:
        img = v["img"]
        if s == 0.25: img = down2(down2(img))
        elif s == 0.5: img = down2(img)
        v["img_s"] = img
    W,H = views[0]["img_s"].shape[1], views[0]["img_s"].shape[0]
    print(f"capture={cap} scale={s} working={W}x{H} views={len(views)}")

    for mode in ["internal","file","transpose","negt"]:
        # nearest source per ref by centre under this mode
        cens = []
        for v in views:
            C = centre(v, mode) if mode!="transpose" else v["t"]
            cens.append(C)
        diffs=[]; n_in=0
        for ri,rv in enumerate(views):
            dists = sorted(((float(np.linalg.norm(cens[j]-cens[ri])),j) for j in range(len(views)) if j!=ri))
            src = views[dists[0][1]]
            td, intr, C = true_depths(cam, rv, mode, W, H, s)
            fx,fy,cx,cy = intr
            Rr,tr,_ = pose(rv,mode); Rs,ts,_ = pose(src,mode)
            # world points: unproject ref pixels at true depth (cam ray * s_param, z component = depth)
            uu,vv = np.meshgrid(np.arange(W,dtype=np.float64),np.arange(H,dtype=np.float64))
            raycam = np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu)],axis=-1).reshape(-1,3)
            # world = R^T (raycam * depth - t)  since campt = R@world + t
            campts = raycam * td[:,None]
            world = (campts - tr) @ Rr   # row-vector: R^T applied = (x @ R)
            # project into source
            sc = world @ Rs.T + ts
            with np.errstate(divide="ignore",invalid="ignore"):
                su = src_fx = (cam["fx"]*s)*sc[:,0]/sc[:,2]; sv = (cam["fy"]*s)*sc[:,1]/sc[:,2]
            # source cx
            if mode=="file":
                scx,scy = s*(cam["cx"]+0.5)-0.5, s*(cam["cy"]+0.5)-0.5
            else:
                scx,scy = cam["cx"]*s-0.5, cam["cy"]*s-0.5
            su = su+scx; sv = sv+scy
            sval, ok = bilinear(src["img_s"], su, sv)
            inside = np.isfinite(td)
            # mutually visible on unit sphere: normal=world point faces both centres
            srcC = cens[dists[0][1]]; refC = cens[ri]
            vis = (np.einsum("ij,ij->i", world, refC-world) > 0) & (np.einsum("ij,ij->i", world, srcC-world) > 0)
            sel = inside & ok & (sc[:,2]>0) & vis
            refv = rv["img_s"].reshape(-1)
            diffs.append(np.abs(refv[sel]-sval[sel])); n_in += int(sel.sum())
        d = np.concatenate(diffs) if diffs else np.array([])
        print(f"[{mode}] point-agreement nearest-src: n={n_in} mean|diff|={d.mean():.4f} "
              f"frac<0.02={np.mean(d<0.02):.4f} frac<0.10={np.mean(d<0.10):.4f} median={np.median(d):.4f}")

    # ---- translated vs warped patch ZNCC at true depth (internal convention, binary's) ----
    mode="internal"; r=args.patch
    # tangent-plane warped: per-pixel plane through true point with normal = sphere normal (world)
    # Frontoparallel-warped: plane z=depth in ref cam.
    stats = {k: [] for k in ["trans","warp_tan","warp_front"]}
    best_err = {k: [] for k in ["trans","warp_tan"]}
    for ri,rv in enumerate(views):
        cens = [-pose(v,mode)[0].T@pose(v,mode)[1] for v in views]
        dists = sorted(((float(np.linalg.norm(cens[j]-cens[ri])),j) for j in range(len(views)) if j!=ri))
        srcs = [views[j] for _,j in dists[:2]]
        td, intr, C = true_depths(cam, rv, mode, W, H, s)
        fx,fy,cx,cy = intr
        Rr,tr,_ = pose(rv,mode)
        depth = td.reshape(H,W)
        uu,vv = np.meshgrid(np.arange(W,dtype=np.float64),np.arange(H,dtype=np.float64))
        raycam = np.stack([(uu-cx)/fx,(vv-cy)/fy,np.ones_like(uu)],axis=-1)
        campts = raycam*np.where(np.isfinite(depth),depth,0)[:,:,None]
        world = (campts-tr)@Rr
        # sample subset: interior, inside, every 3rd px
        cand = []
        for y in range(r,H-r,3):
            for x in range(r,W-r,3):
                if np.isfinite(depth[y,x]):
                    cand.append((x,y))
        if not cand: continue
        cand = np.array(cand)
        refpatch = np.stack([rv["img_s"][y-r:y+r+1, x-r:x+r+1] for x,y in cand])  # N,ps,ps
        refpatch = refpatch.reshape(len(cand),-1)
        refm = refpatch.mean(1,keepdims=True); refc = refpatch-refm
        refv = np.sqrt((refc**2).sum(1))
        keep = refv>1e-6
        cand, refc, refv = cand[keep], refc[keep], refv[keep]
        # true world points of candidates
        wp = world[cand[:,1],cand[:,0]]  # N,3
        for si,src in enumerate(srcs):
            Rs,ts,_ = pose(src,mode)
            scx,scy = cam["cx"]*s-0.5, cam["cy"]*s-0.5
            spos = wp@Rs.T+ts
            su = (cam["fx"]*s)*spos[:,0]/spos[:,2]+scx; sv=(cam["fy"]*s)*spos[:,1]/spos[:,2]+scy
            srcC = -Rs.T@ts
            vis = np.einsum("ij,ij->i", wp, srcC-wp) > 0
            # translated
            ps = []
            for dy in range(-r,r+1):
                for dx in range(-r,r+1):
                    val,ok = bilinear(src["img_s"], su+dx, sv+dy); ps.append(val)
            P = np.stack(ps,1); okall = np.isfinite(P).all(1)
            Pc = P-P.mean(1,keepdims=True); pv = np.sqrt((Pc**2).sum(1))
            ncc = np.where(okall&(pv>1e-9), (refc*Pc).sum(1)/np.maximum(refv*pv,1e-12), np.nan)
            stats["trans"].append(np.where(vis, ncc, np.nan))
            # warped tangent: sample offsets: unproject offset pixel ray at plane through wp normal=wp/|wp| (sphere)
            for key,planefn in [("warp_tan",None),("warp_front",None)]:
                ps=[]
                okm = np.ones(len(cand),bool)
                for dy in range(-r,r+1):
                    for dx in range(-r,r+1):
                        ox = cand[:,0]+dx; oy = cand[:,1]+dy
                        ocam_ray = np.stack([(ox-cx)/fx,(oy-cy)/fy,np.ones(len(cand))],axis=1)  # cam ray z=1
                        if key=="warp_front":
                            # plane z_ref = depth_cand (in ref cam): offsetdepth = depth
                            offd = depth[cand[:,1],cand[:,0]]
                            ocam = ocam_ray*offd[:,None]
                        else:
                            # tangent plane in ref cam frame: point cam = campts_cand; normal_cam = Rr @ (wp/|wp|)
                            nworld = wp/np.linalg.norm(wp,axis=1,keepdims=True)
                            ncam = nworld@Rr.T
                            ccand = raycam[cand[:,1],cand[:,0]]*depth[cand[:,1],cand[:,0]][:,None]
                            # flip plane sign so normal faces along the ray (+z cam); (n,d)->(-n,-d) same plane
                            sgn = np.sign(np.einsum("ij,ij->i",ncam,ccand)); sgn[sgn==0]=1
                            ncam = ncam*sgn[:,None]
                            dpl = np.einsum("ij,ij->i",ncam,ccand)
                            den = np.einsum("ij,ij->i",ncam,ocam_ray)
                            offd = np.where(den>1e-9, dpl/np.maximum(den,1e-12), np.nan)
                            ocam = ocam_ray*offd[:,None]
                        ow = (ocam-tr)@Rr
                        osc = ow@Rs.T+ts
                        with np.errstate(divide="ignore",invalid="ignore"):
                            ou = (cam["fx"]*s)*osc[:,0]/osc[:,2]+scx; ov=(cam["fy"]*s)*osc[:,1]/osc[:,2]+scy
                        val,ok = bilinear(src["img_s"], ou, ov)
                        okm &= ok & (osc[:,2]>0) & np.isfinite(offd)
                        ps.append(val)
                P = np.stack(ps,1); Pc = P-P.mean(1,keepdims=True); pv=np.sqrt((Pc**2).sum(1))
                ncc = np.where(okm&(pv>1e-9), (refc*Pc).sum(1)/np.maximum(refv*pv,1e-12), np.nan)
                stats[key].append(np.where(vis, ncc, np.nan))
    for k,vv in stats.items():
        a = np.concatenate(vv); a=a[np.isfinite(a)]
        print(f"patch@{k}: n={len(a)} ZNCC mean={a.mean():.4f} median={np.median(a):.4f} frac>0.8={np.mean(a>0.8):.4f} frac>0.5={np.mean(a>0.5):.4f}")

if __name__=="__main__":
    main()
