#!/usr/bin/env python3
"""Probe existing binary knobs on one capture; audit like the harness."""
import json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import run_cpu_usability as H

EXE = r"D:\ARCMesh\cpu-reconstruction-usability-20261213\build-before\arcmesh.exe"
ROOT = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\knob-probes")
CAP = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes\sphere-checker8-v8")
CAP_H = Path(r"D:\ARCMesh\cpu-reconstruction-usability-20261213\scenes\sphere-hash8-v8")
import os
env = dict(os.environ); env["PATH"] = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin" + os.pathsep + env.get("PATH","")

def run_case(name, cap, extra):
    run = ROOT/name/"run"
    if run.exists():
        print(f"{name}: exists, skip"); return
    truth = json.loads((cap/"truth.json").read_text()); b = truth["declared_depth_bounds"]
    argv = [EXE,"reconstruct","--geometry-only","--model",str(cap/"model"),"--images",str(cap/"images"),
            "--run",str(run),"--device","cpu","--planes","64","--patch","2","--min-support","1",
            "--sources-per-view","2","--scale","0.25","--depth-min",repr(float(b["min"])),
            "--depth-max",repr(float(b["max"])),"--json"] + extra
    # dedupe flags: later wins is NOT binary semantics for repeated flags (last wins in parsers generally);
    # strip earlier occurrences of flags present in extra
    p = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=1800)
    (ROOT/name).mkdir(parents=True, exist_ok=True)
    (ROOT/name/"argv.txt").write_text(" ".join(argv)+f"\nrc={p.returncode}\n"+p.stderr[-2000:], encoding="utf-8")
    if p.returncode != 0:
        print(f"{name}: rc={p.returncode} {p.stderr[:300]}"); return
    verts, faces = H.read_ply(run/"mesh.ply")
    a = H.ply_audit(verts,faces); vol = H.signed_volume(verts,faces); err = H.surface_errors("sphere",verts)
    voxel = float(json.loads((run/"voxel.json").read_text()).get("used",0.0))
    import numpy as np
    d = H.depth_diagnostics(run,"sphere",voxel)
    print(f"{name}: mean={err.mean():.4f} p95={np.quantile(err,0.95):.4f} max={err.max():.4f} comp={a['components']} "
          f"largest={a['largest_component_face_fraction']:.3f} volrel={(vol-H.SPHERE_VOLUME)/H.SPHERE_VOLUME:.4f} "
          f"depthmed={d.get('err_median_abs')} frac<=0.1={d.get('frac_le_0.10')} voxel={voxel:.4f} extra={extra}")

cases = [
    ("k1-refine16-src7-trim", CAP, ["--refine","16","--refine-sources","7","--refine-trim-worst"]),
    ("k2-refine16-src7-trim-cons2", CAP, ["--refine","16","--refine-sources","7","--refine-trim-worst","--consistency","2"]),
    ("k3-refine8-src2", CAP, ["--refine","8"]),
    ("k4-hash-refine16-src7-trim", CAP_H, ["--refine","16","--refine-sources","7","--refine-trim-worst"]),
    ("k5-refine16-src7-trim-patch4", CAP, ["--patch","4","--refine","16","--refine-sources","7","--refine-trim-worst"]),
    ("k6-cons2-only", CAP, ["--consistency","2"]),
]
only = sys.argv[1:] if len(sys.argv)>1 else None
for name,cap,extra in cases:
    if only and name not in only: continue
    run_case(name,cap,extra)
