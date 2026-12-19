#!/usr/bin/env python3
import json, subprocess, sys, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import run_cpu_usability as H
EXE = r"D:\ARCMesh\cpu-reconstruction-usability-20261213\build-before\arcmesh.exe"
ROOT = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\combo-probes")
env = dict(os.environ); env["PATH"] = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin" + os.pathsep + env.get("PATH","")
def run_case(name, capname, extra):
    cap = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes")/capname
    run = ROOT/name/"run"
    if run.exists(): print(name,"exists skip"); return
    truth=json.loads((cap/"truth.json").read_text()); b=truth["declared_depth_bounds"]
    argv=[EXE,"reconstruct","--geometry-only","--model",str(cap/"model"),"--images",str(cap/"images"),
          "--run",str(run),"--device","cpu","--planes","64","--patch","2","--min-support","1",
          "--sources-per-view","2","--scale","0.25","--depth-min",repr(float(b["min"])),
          "--depth-max",repr(float(b["max"])),"--json"]
    # later flags win in binary parsers (verify via argv log); simple append is used by acceptance too
    argv+=extra
    p=subprocess.run(argv,capture_output=True,text=True,env=env,timeout=3600)
    (ROOT/name).mkdir(parents=True,exist_ok=True)
    (ROOT/name/"argv.txt").write_text(" ".join(argv)+f"\nrc={p.returncode}\n"+p.stderr[-1500:],encoding="utf-8")
    if p.returncode!=0: print(name,"rc",p.returncode,p.stderr[:500]); return
    verts,faces=H.read_ply(run/"mesh.ply"); a=H.ply_audit(verts,faces); vol=H.signed_volume(verts,faces); err=H.surface_errors("sphere",verts)
    voxel=float(json.loads((run/"voxel.json").read_text()).get("used",0.0))
    d=H.depth_diagnostics(run,"sphere",voxel)
    print(f"{name}: mean={err.mean():.4f} med={np.median(err):.4f} p95={np.quantile(err,0.95):.4f} max={err.max():.4f} comp={a['components']} largest={a['largest_component_face_fraction']:.3f} volrel={(vol-H.SPHERE_VOLUME)/H.SPHERE_VOLUME:.4f} depthmed={d.get('err_median_abs')} frac<=0.1={d.get('frac_le_0.10')} voxel={voxel:.4f}", flush=True)

cases=[
 ("c1-A4-ref8-cons2","sphere-hash8-v32",["--refine","8","--consistency","2"]),
 ("c2-A4-p4-s05-ref8-cons2","sphere-hash8-v32",["--patch","4","--scale","0.5","--refine","8","--consistency","2"]),
 ("c3-A2-s1-p4-ref8-cons2","sphere-hash8-v8",["--scale","1.0","--patch","4","--refine","8","--consistency","2"]),
 ("c4-A1-s1-p4-ref8-cons2","sphere-checker8-v8",["--scale","1.0","--patch","4","--refine","8","--consistency","2"]),
 ("c5-A3-ref8-cons2","sphere-checker8-v32",["--refine","8","--consistency","2"]),
 ("c6-A4-src7-ref8trim-cons2","sphere-hash8-v32",["--sources-per-view","7","--refine","8","--refine-sources","7","--refine-trim-worst","--consistency","2"]),
 ("c7-A4-p4-s05-ref8-cons2-mw2","sphere-hash8-v32",["--patch","4","--scale","0.5","--refine","8","--consistency","2","--extract-min-weight","2"]),
 ("c8-A4-p4-s05-ref8-cons2-mw4cs","sphere-hash8-v32",["--patch","4","--scale","0.5","--refine","8","--consistency","2","--extract-min-weight","4","--extract-component-support"]),
 ("c9-A1-p4-s05-ref8-cons2","sphere-checker8-v8",["--patch","4","--scale","0.5","--refine","8","--consistency","2"]),
 ("c10-A1-p4-s05-ref8-cons2-mw2","sphere-checker8-v8",["--patch","4","--scale","0.5","--refine","8","--consistency","2","--extract-min-weight","2"]),
]
only=sys.argv[1:] or None
for n,c,e in cases:
    if only and n not in only: continue
    run_case(n,c,e)
