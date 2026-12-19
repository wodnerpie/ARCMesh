#!/usr/bin/env python3
"""One frozen confirmation arm/capture attempt (CPU only).

Inference input is the capture's RGB image directory only. This runner never
opens a vault. It refuses an existing output directory, hashes every input and
the executable before running, and records argv/rc/timings/stdout/stderr plus
published artifact hashes. One invocation = one attempt; failures are recorded,
never retried.

Arms:
  default  shipped path: plain `align --device cpu`, then (if a model exists)
           plain `reconstruct --device cpu`.
  photos   `arcmesh photos --images ... --output ... --device cpu --json`.
"""
import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
ONEAPI_BIN = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_json(text: str):
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start < 0:
        return None
    try:
        value, _ = decoder.raw_decode(text[start:])
        return value
    except json.JSONDecodeError:
        return None


def run_cmd(argv, logpath: Path, timeout: int):
    started = time.time()
    env = dict(os.environ)
    if os.path.isdir(ONEAPI_BIN):
        env["PATH"] = ONEAPI_BIN + os.pathsep + env.get("PATH", "")
    try:
        proc = subprocess.run([str(arg) for arg in argv], capture_output=True,
                              text=True, env=env, timeout=timeout)
        rc, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = -999
        stdout = exc.stdout or ""
        stderr = (exc.stderr or "") + "\nTIMEOUT"
    elapsed = time.time() - started
    logpath.parent.mkdir(parents=True, exist_ok=True)
    logpath.write_text(f"argv: {shlex.join([str(arg) for arg in argv])}\n"
                       f"rc: {rc}\nseconds: {elapsed:.3f}\n"
                       f"--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n",
                       encoding="utf-8")
    return rc, stdout, stderr, elapsed


def artifact(path: Path):
    if not path.is_file():
        return {"exists": False}
    return {"exists": True, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", choices=("default", "photos"), required=True)
    parser.add_argument("--tag", default="")
    parser.add_argument("--timeout", type=int, default=5400)
    args = parser.parse_args()
    exe = Path(args.exe).resolve()
    images = Path(args.images).resolve()
    out = Path(args.out).resolve()
    if not exe.is_file():
        raise SystemExit(f"exe missing: {exe}")
    if not images.is_dir():
        raise SystemExit(f"images missing: {images}")
    if out.exists():
        raise SystemExit(f"refusing existing output: {out}")

    files = sorted(path for path in images.iterdir() if path.is_file())
    bad = [path.name for path in files if path.suffix.lower() not in IMG_EXT]
    if bad:
        raise SystemExit(f"non-image files in images dir: {bad}")
    if len(files) < 3:
        raise SystemExit(f"need >=3 images, found {len(files)}")
    out.mkdir(parents=True)
    provenance = {
        "schema_version": 1,
        "tag": args.tag,
        "arm": args.arm,
        "exe": str(exe),
        "exe_sha256": sha256_file(exe),
        "images": str(images),
        "image_count": len(files),
        "images_sha256": {path.name: sha256_file(path) for path in files},
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "inference_input": "unordered RGB images only",
        "truth_used": False,
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    if args.arm == "default":
        model = out / "model"
        argv = [exe, "align", "--images", images, "--output", model,
                "--device", "cpu", "--json"]
        rc, stdout, stderr, seconds = run_cmd(argv, out / "logs" / "align.txt",
                                              args.timeout)
        align_report = parse_json(stdout)
        provenance["align"] = {
            "argv": [str(arg) for arg in argv], "rc": rc, "seconds": seconds,
            "registered": (align_report or {}).get("images_registered"),
            "used": (align_report or {}).get("images_used"),
            "failure": (align_report or {}).get("failure"),
            "auto_policy": (align_report or {}).get("auto_policy"),
        }
        model_files = sorted(str(path.relative_to(model))
                             for path in model.rglob("*") if path.is_file()) \
            if model.is_dir() else []
        provenance["align"]["model_files"] = model_files
        if rc == 0 and model_files:
            run = out / "run"
            argv2 = [exe, "reconstruct", "--model", model, "--images", images,
                     "--run", run, "--device", "cpu", "--json"]
            rc2, stdout2, stderr2, seconds2 = run_cmd(
                argv2, out / "logs" / "reconstruct.txt", args.timeout)
            reconstruct_report = parse_json(stdout2)
            provenance["reconstruct"] = {
                "argv": [str(arg) for arg in argv2], "rc": rc2,
                "seconds": seconds2,
                "ok": (reconstruct_report or {}).get("ok"),
                "failed_stage": (reconstruct_report or {}).get("failed_stage"),
                "failure_reason": (reconstruct_report or {}).get("failure_reason"),
                "mesh": artifact(run / "mesh.ply"),
                "glb": artifact(run / "model.glb"),
            }
        else:
            provenance["reconstruct"] = {"status": "not-run-align-failed"}
    else:
        photos_out = out / "photos"
        argv = [exe, "photos", "--images", images, "--output", photos_out,
                "--device", "cpu", "--json"]
        rc, stdout, stderr, seconds = run_cmd(argv, out / "logs" / "photos.txt",
                                              args.timeout)
        report = parse_json(stdout)
        provenance["photos"] = {
            "argv": [str(arg) for arg in argv], "rc": rc, "seconds": seconds,
            "ok": (report or {}).get("ok"),
            "failed_stage": (report or {}).get("failed_stage"),
            "reason": (report or {}).get("reason"),
            "align": (report or {}).get("align"),
            "capture_envelope": (report or {}).get("capture_envelope"),
        }
        provenance["mesh"] = artifact(photos_out / "run" / "mesh.ply")
        provenance["glb"] = artifact(photos_out / "run" / "model.glb")
        if (photos_out / "photos.json").is_file():
            provenance["photos_json_sha256"] = sha256_file(photos_out / "photos.json")

    provenance["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out / "provenance.json").write_text(
        json.dumps(provenance, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=1, sort_keys=True))
    return 0 if provenance.get("photos", {}).get("ok", True) else 1


if __name__ == "__main__":
    sys.exit(main())
