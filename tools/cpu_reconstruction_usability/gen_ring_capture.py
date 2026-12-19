#!/usr/bin/env python3
"""Narrow-baseline ring capture of the analytic unit sphere (envelope test).

24 cameras on a 15deg azimuth ring at 20deg elevation, distance 3, focal
from the same coverage formula as syntheticCameras. Exact analytic
ray-sphere rendering; albedo = world-space hash/checker identical in form to
synth-capture. Evaluation fixture only.
Usage: python gen_ring_capture.py <out> [--texture hash|checker] [--views 24] [--step-deg 15]
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, str(Path(__file__).parent))
from run_cpu_usability import true_depths, quat_from_rotation, splitmix64, linear_to_srgb8

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--texture", default="hash")
ap.add_argument("--views", type=int, default=24); ap.add_argument("--step-deg", type=float, default=15.0)
ap.add_argument("--elevation-deg", type=float, default=20.0); ap.add_argument("--cells", type=float, default=8.0)
args = ap.parse_args()
cap = Path(args.out); (cap/"images").mkdir(parents=True, exist_ok=True); (cap/"model").mkdir(parents=True, exist_ok=True)
W=H=256; dist=3.0; radius=1.0
focal = 0.7*0.5*256*math.sqrt(dist*dist/(radius*radius)-1.0)
el = math.radians(args.elevation_deg)
lines=[]
for v in range(args.views):
    az = math.radians(v*args.step_deg)
    direction = np.array([math.cos(el)*math.sin(az), math.sin(el), math.cos(el)*math.cos(az)])
    eye = direction*dist
    fwd = -direction
    up = np.array([0.,1.,0.]); right = np.cross(fwd,up); right/=np.linalg.norm(right); down=np.cross(fwd,right)
    R = np.stack([right,down,fwd]); t = -(R@eye)
    cam = {"R":R,"t":t,"fx":focal,"fy":focal,"cx":0.5*W,"cy":0.5*H}
    depth = true_depths("sphere",cam,W,H).reshape(H,W)
    uu,vv = np.meshgrid(np.arange(W,dtype=np.float64),np.arange(H,dtype=np.float64))
    rays = np.stack([(uu-0.5*W)/focal,(vv-0.5*H)/focal,np.ones_like(uu)],axis=-1)@R
    hit = np.isfinite(depth)
    pts = eye[None,None,:]+rays*np.where(hit,depth,0)[:,:,None]
    s=float(args.cells)
    if args.texture=="hash":
        cell=np.floor(pts*s).astype(np.int64); hv=np.zeros(cell.shape[:2],dtype=np.uint64)
        for ax in range(3):
            hv=splitmix64(hv^splitmix64(cell[:,:,ax].astype(np.uint64)+np.uint64(0x9E3779B97F4A7C15)))
        alb=0.1+0.8*(hv>>np.uint64(11)).astype(np.float64)*(1.0/9007199254740992.0)
    else:
        parity=np.floor(pts[:,:,0]*s)+np.floor(pts[:,:,1]*s); dark=np.mod(parity,2.0)!=0
        val=np.where(dark,0.1,0.9); mod=0.05*np.sin(2*math.pi*2*(pts[:,:,0]+pts[:,:,1]))
        alb=np.clip(val+mod,0,1)
    alb=np.where(hit,alb,0.0)
    img8=linear_to_srgb8(alb); rgb=np.stack([img8]*3,axis=-1)
    name=f"view-{v+1:03d}.png"; Image.fromarray(rgb).save(cap/"images"/name)
    q=quat_from_rotation(R)
    lines.append(f"{v+1} {q[0]:.17g} {q[1]:.17g} {q[2]:.17g} {q[3]:.17g} {t[0]:.17g} {t[1]:.17g} {t[2]:.17g} 1 {name}\n\n")
(cap/"model"/"cameras.txt").write_text(f"# Camera list\n# Number of cameras: 1\n1 PINHOLE {W} {H} {focal:.17g} {focal:.17g} {0.5*W:.17g} {0.5*H:.17g}\n",encoding="utf-8")
(cap/"model"/"images.txt").write_text("# Image list\n# Number of images: %d, mean observations per image: 0\n"%args.views+"".join(lines),encoding="utf-8")
(cap/"model"/"points3D.txt").write_text("# Number of points: 0\n",encoding="utf-8")
margin=0.25*radius+0.1
truth={"shape":"sphere","texture":args.texture,"views":args.views,"step_deg":args.step_deg,
 "elevation_deg":args.elevation_deg,"cells_per_unit":args.cells,
 "declared_depth_bounds":{"min":dist-radius-margin,"max":dist+radius+margin}}
(cap/"truth.json").write_text(json.dumps(truth)+"\n",encoding="utf-8")
print("wrote",cap,truth)
