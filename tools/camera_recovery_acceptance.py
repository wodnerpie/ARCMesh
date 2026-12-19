#!/usr/bin/env python3
"""Binary acceptance for the CPU auto-policy release decision (2026-12-14).

Generates two fresh synthetic sphere captures (ring + fibonacci, shuffled hex
filenames, no order cues), then checks the user-facing contract of
`arcmesh align --device cpu` on the binary under test:

  A. ring + --auto-policy: retry triggers, is adopted, registers >= 20/24.
  B. ring + --verifier native (explicit): auto-policy never triggers and the
     legacy default registers only a few views (explicit choice protected).
  C. fibonacci + plain (shipped demoted default): auto-policy does not
     trigger; registered count and failure string match the explicit-native
     run exactly (default diagnostics preserved).
  D. fibonacci + --verifier native: reference for C.
  E. fibonacci + --auto-policy: adoption invariant - if used, the published
     result has no failure; if not used, registered/failure match C exactly
     (a failed retry never rewrites the first run's refusal, however many
     views it registered - the K4 regression).

Inference input is unordered RGB alone. Exit code 0 iff every check passes.
Usage: python camera_recovery_acceptance.py --exe PATH --work DIR
"""
import argparse, hashlib, json, math, os, subprocess, sys
import numpy as np
from PIL import Image


def texture(rng, speckle, pts):
    acc = np.zeros((len(pts), 3))
    q = pts * speckle
    k = 0
    for freq in (1.0, 2.3, 4.7, 9.1):
        for ch in range(3):
            w = rng.normal(size=3)
            w = w / (np.linalg.norm(w) + 1e-12) * freq
            phi = rng.uniform(0, 2 * math.pi)
            acc[:, ch] += (0.55 / 1.6 ** k) * np.cos(q @ w + phi)
            k += 1
    return np.clip(0.35 + 0.65 * acc, 0.02, 0.98)


def render_scene(out_dir, seed, pattern, views=24, size=320, speckle=24.0,
                 focal_factor=1.05):
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    tex_terms = []
    for freq in (1.0, 2.3, 4.7, 9.1):
        for ch in range(3):
            w = rng.normal(size=3)
            w = w / (np.linalg.norm(w) + 1e-12) * freq
            tex_terms.append((ch, w, rng.uniform(0, 2 * math.pi),
                              0.55 / 1.6 ** (len(tex_terms) // 3)))
    light = rng.normal(size=3)
    light /= np.linalg.norm(light)
    if pattern == "ring":
        dirs = []
        per = views // 2
        for el in (25.0, -15.0):
            for i in range(per):
                az = 2 * math.pi * i / per
                elr = math.radians(el)
                dirs.append([math.cos(az) * math.cos(elr),
                             math.sin(az) * math.cos(elr), math.sin(elr)])
        dirs = np.array(dirs)
    else:
        i = np.arange(views) + 0.5
        phi = np.arccos(1 - 2 * i / views)
        th = math.pi * (3 - math.sqrt(5)) * i
        dirs = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi),
                         np.cos(phi)], axis=1)
    dirs = dirs + rng.normal(scale=math.radians(2.0), size=dirs.shape)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    names = [hashlib.sha256(f"{seed}:{i}".encode()).hexdigest()[:16] + ".png"
             for i in range(views)]
    focal = focal_factor * size
    us, vs = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    cx = cy = (size - 1) / 2.0
    for vi in range(views):
        centre = dirs[vi] * 3.3 * (1 + rng.uniform(-0.2, 0.2))
        fwd = -centre / np.linalg.norm(centre)
        up_ref = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up_ref)
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        R = np.stack([right, -up, fwd], axis=0)  # world -> camera
        dc = np.stack([(us.ravel() - cx) / focal, (vs.ravel() - cy) / focal,
                       np.ones(size * size)], axis=1)
        dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        dw = dc @ R
        # ray-sphere (unit sphere at origin)
        b = dw @ centre
        c = float(centre @ centre) - 1.0
        disc = b * b - c
        ok = disc > 0
        t = np.where(ok, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
        t = np.where(t > 0, t, np.inf)
        hit = np.isfinite(t)
        img = np.zeros((size * size, 3))
        if hit.any():
            p = centre + dw[hit] * t[hit, None]
            alb = np.zeros((len(p), 3))
            q = p * speckle
            for ch, w, phi_, amp in tex_terms:
                alb[:, ch] += amp * np.cos(q @ w + phi_)
            alb = np.clip(0.35 + 0.65 * alb, 0.02, 0.98)
            ndotl = np.clip((p / np.linalg.norm(p, axis=1, keepdims=True)) @ light, 0, None)
            img[hit] = alb * (0.35 + 0.75 * ndotl[:, None])
        img = np.clip(img.reshape(size, size, 3) +
                      rng.normal(scale=0.01, size=(size, size, 3)), 0, 1)
        Image.fromarray((img * 255).round().astype(np.uint8)).save(
            os.path.join(out_dir, names[int(rng.permutation(views)[0] if False else vi)]))
    return out_dir


def run_align(exe, images, out, extra):
    if os.path.exists(out):
        raise RuntimeError(f"refusing existing output {out}")
    env = dict(os.environ)
    intel = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"
    if os.path.isdir(intel):
        env["PATH"] = intel + os.pathsep + env.get("PATH", "")
    argv = [exe, "align", "--images", images, "--output", out,
            "--device", "cpu", "--json"] + extra
    r = subprocess.run(argv, capture_output=True, text=True, env=env)
    try:
        report = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        report = {"failure": f"no JSON report (rc={r.returncode})",
                  "images_registered": -1, "auto_policy": {}}
    return r.returncode, report


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--work", required=True)
    args = ap.parse_args()
    if os.path.exists(args.work):
        # Rerunnable under CTest: nest under a per-process directory rather
        # than overwriting a previous run's evidence.
        args.work = f"{args.work}-{os.getpid()}"
    os.makedirs(args.work)
    ring = render_scene(os.path.join(args.work, "ring"), seed=701, pattern="ring")
    fib = render_scene(os.path.join(args.work, "fib"), seed=702, pattern="fibonacci",
                       speckle=24.0, focal_factor=0.95, size=320)
    results = []

    rc, rep = run_align(args.exe, ring, os.path.join(args.work, "a-out"), ["--auto-policy"])
    ap_ = rep.get("auto_policy", {})
    results.append(check("A ring --auto-policy adopts and registers",
                         rc == 0 and ap_.get("triggered") and ap_.get("used")
                         and rep["images_registered"] >= 20 and not rep["failure"],
                         f"rc={rc} reg={rep['images_registered']} auto={ap_} failure={rep['failure']!r}"))

    rc_b, rep_b = run_align(args.exe, ring, os.path.join(args.work, "b-out"),
                            ["--verifier", "native"])
    results.append(check("B ring explicit native bypasses auto-policy",
                         not rep_b.get("auto_policy", {}).get("triggered")
                         and rep_b["images_registered"] <= 6,
                         f"rc={rc_b} reg={rep_b['images_registered']} auto={rep_b.get('auto_policy')}"))

    rc_c, rep_c = run_align(args.exe, fib, os.path.join(args.work, "c-out"), [])
    rc_d, rep_d = run_align(args.exe, fib, os.path.join(args.work, "d-out"),
                            ["--verifier", "native"])
    results.append(check("C fib plain default is legacy (not triggered)",
                         not rep_c.get("auto_policy", {}).get("triggered"),
                         f"rc={rc_c} reg={rep_c['images_registered']} auto={rep_c.get('auto_policy')}"))
    results.append(check("D fib plain diagnostics equal explicit-native default",
                         rep_c["images_registered"] == rep_d["images_registered"]
                         and rep_c["failure"] == rep_d["failure"],
                         f"plain=({rep_c['images_registered']}, {rep_c['failure']!r}) "
                         f"native=({rep_d['images_registered']}, {rep_d['failure']!r})"))

    rc_e, rep_e = run_align(args.exe, fib, os.path.join(args.work, "e-out"),
                            ["--auto-policy"])
    ap_e = rep_e.get("auto_policy", {})
    if ap_e.get("used"):
        ok_e = not rep_e["failure"]
        detail_e = f"used=true with empty failure (reg={rep_e['images_registered']})"
    else:
        ok_e = (rep_e["images_registered"] == rep_c["images_registered"]
                and rep_e["failure"] == rep_c["failure"])
        detail_e = (f"used=false preserves default (reg={rep_e['images_registered']}, "
                    f"policy_reg={ap_e.get('policy_registered')}, failure={rep_e['failure']!r})")
    results.append(check("E fib --auto-policy adoption invariant", ok_e, detail_e))

    print("ACCEPTANCE", "PASS" if all(results) else "FAIL",
          f"({sum(results)}/{len(results)} checks)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
