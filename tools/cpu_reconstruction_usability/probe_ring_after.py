#!/usr/bin/env python3
import json, subprocess, sys, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import run_cpu_usability as H
EXE = r"D:\ARCMesh\cpu-reconstruction-usability-20261213\build-after\arcmesh.exe"
ROOT = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\ring-probes-after")
env = dict(os.environ); env["PATH"] = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin" + os.pathsep + env.get("PATH","")
def run_case(name, capname, extra):
    cap = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes")/capname
    run = ROOT/name/"run"
    if run.exists(): print(name,"exists skip"); return
    truth=json.loads((cap/"truth.json").read_text()); b=truth["declared_depth_bounds"]
    argv=[EXE,"reconstruct","--geometry-only","--model",str(cap/"model"),"--images",str(cap/"images"),
          "--run",str(run),"--device","cpu","--planes","64","--patch","2","--min-support","1",
          "--sources-per-view","2","--scale","0.25","--depth-min",repr(float(b["min"])),
          "--depth-max",repr(float(b["max"])),"--json"]+extra
    p=subprocess.run(argv,capture_output=True,text=True,env=env,timeout=1800)
    (ROOT/name).mkdir(parents=True,exist_ok=True)
    (ROOT/name/"argv.txt").write_text(" ".join(argv)+f"\nrc={p.returncode}\n"+p.stderr[-1500:],encoding="utf-8")
    if p.returncode!=0: print(name,"rc",p.returncode,p.stderr[:400]); return
    verts,faces=H.read_ply(run/"mesh.ply"); a=H.ply_audit(verts,faces); vol=H.signed_volume(verts,faces); err=H.surface_errors("sphere",verts)
    voxel=float(json.loads((run/"voxel.json").read_text()).get("used",0.0))
    d=H.depth_diagnostics(run,"sphere",voxel)
    print(f"{name}: mean={err.mean():.4f} med={np.median(err):.4f} p95={np.quantile(err,0.95):.4f} max={err.max():.4f} comp={a['components']} largest={a['largest_component_face_fraction']:.3f} volrel={(vol-H.SPHERE_VOLUME)/H.SPHERE_VOLUME:.4f} depthmed={d.get('err_median_abs')} frac<=0.1={d.get('frac_le_0.10')} in_cov={d.get('inside_coverage')} bg={d.get('bg_valid')}")

cases=[
 ("r1-ring24-hash-base","ring24-hash8-el20",[]),
 ("r2-ring24-hash-cons2","ring24-hash8-el20",["--consistency","2"]),
 ("r3-ring24-hash-refine8","ring24-hash8-el20",["--refine","8"]),
 ("r4-ring24-checker-base","ring24-checker8-el20",[]),
 ("r5-ring24-hash-refine8-cons2","ring24-hash8-el20",["--refine","8","--consistency","2"]),
]
only=sys.argv[1:] or None
for n,c,e in cases:
    if only and n not in only: continue
    run_case(n,c,e)
