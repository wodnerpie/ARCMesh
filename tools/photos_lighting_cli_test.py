#!/usr/bin/env python3
"""Fast CLI contract regression for the promoted photos-v6 lighting path.

Uses a one-image directory so alignment refuses immediately while the command still
emits its photos.json contract. Verifies:
  - default photos is policy photos-v6 with the photometric_normalization fields,
    enabled=true and applied=false on the too-small input, align refusal and no mesh;
  - explicit --experimental-lighting-robustness selects the identical default contract;
  - combining the lighting flag with the experimental subject-isolation branch is a
    usage error (mutually exclusive).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    exe = args.exe
    work_root = Path(args.work)
    work_root.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="photos-lighting-cli-", dir=work_root))
    images = work / "images"
    images.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(630)
    arr = rng.integers(20, 220, size=(64, 64, 3), dtype=np.uint8)
    Image.fromarray(arr).save(images / "only.png")
    env = dict(os.environ)
    intel = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"
    if os.path.isdir(intel):
        env["PATH"] = intel + os.pathsep + env.get("PATH", "")
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        print(("PASS" if cond else "FAIL") + "  " + name + (": " + detail if detail else ""))
        ok = ok and bool(cond)

    def run(tag, extra):
        out = work / ("out-" + tag)
        if out.exists():
            raise SystemExit(f"refusing existing test output {out}")
        p = subprocess.run([exe, "photos", "--images", str(images), "--output", str(out),
                            "--device", "cpu", "--json"] + extra,
                           capture_output=True, text=True, env=env, timeout=120)
        report = json.loads((out / "photos.json").read_text()) if (out / "photos.json").is_file() else {}
        return p, out, report

    p_def, out_def, rep_def = run("default", [])
    pn = rep_def.get("photometric_normalization", {})
    check("default refuses", p_def.returncode != 0 and rep_def.get("ok") is False and
          rep_def.get("failed_stage") == "align", str(rep_def.get("reason", ""))[:80])
    check("default is photos-v6", rep_def.get("policy") == "photos-v6" and
          rep_def.get("publication_policy") == "surface-quality-v1" and
          rep_def.get("inference_input") == "unordered RGB images only" and
          rep_def.get("truth_used") is False and rep_def.get("masks_used") is False and
          rep_def.get("fixture_metadata_used") is False)
    check("default photometric contract", pn.get("enabled") is True and
          pn.get("applied") is False and pn.get("version") == "photometric-v1")
    check("default no mesh", not (out_def / "run/mesh.ply").exists() and
          not (out_def / "run/model.glb").exists())

    p_flag, out_flag, rep_flag = run("lighting", ["--experimental-lighting-robustness"])
    pn_flag = rep_flag.get("photometric_normalization", {})
    check("explicit lighting alias matches default",
          p_flag.returncode == p_def.returncode and
          rep_flag.get("policy") == "photos-v6" and
          rep_flag.get("ok") is rep_def.get("ok") and
          pn_flag.get("enabled") is True and pn_flag.get("applied") is False and
          not (out_flag / "run/mesh.ply").exists() and
          not (out_flag / "run/model.glb").exists())

    p_both, _, _ = run("both", ["--experimental-lighting-robustness",
                                "--experimental-subject-isolation"])
    check("mutually exclusive refusal", p_both.returncode != 0 and
          "at most one experimental branch" in p_both.stderr)

    # Exported-texture/colour fidelity candidate branch contract.
    p_fid, out_fid, rep_fid = run("fidelity", ["--experimental-texture-fidelity"])
    pn_fid = rep_fid.get("photometric_normalization", {})
    tf = rep_fid.get("texture_fidelity") or {}
    check("fidelity candidate refuses the too-small input at align",
          p_fid.returncode != 0 and rep_fid.get("ok") is False and
          rep_fid.get("failed_stage") == "align" and
          not (out_fid / "run/mesh.ply").exists() and
          not (out_fid / "run/model.glb").exists())
    check("fidelity candidate records photos-v8 and texture_fidelity contract",
          rep_fid.get("policy") == "photos-v8" and
          rep_fid.get("publication_policy") == "surface-quality-v1" and
          rep_fid.get("inference_input") == "unordered RGB images only" and
          rep_fid.get("truth_used") is False and
          pn_fid.get("enabled") is True and pn_fid.get("applied") is False and
          tf.get("enabled") is True and tf.get("version") == "albedo-recovery-v2" and
          tf.get("fit") is None)
    p_fid_both, _, _ = run("fidelity-both", ["--experimental-texture-fidelity",
                                             "--experimental-subject-isolation"])
    check("fidelity and subject isolation are mutually exclusive",
          p_fid_both.returncode != 0 and
          "at most one experimental branch" in p_fid_both.stderr)
    p_fid_light, _, rep_fid_light = run(
        "fidelity-lighting", ["--experimental-texture-fidelity",
                              "--experimental-lighting-robustness"])
    check("fidelity branch accepts the retained lighting alias",
          p_fid_light.returncode != 0 and rep_fid_light.get("policy") == "photos-v8" and
          (rep_fid_light.get("texture_fidelity") or {}).get("enabled") is True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
