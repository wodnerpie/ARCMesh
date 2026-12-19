"""W73 evaluator (evaluation only): fail-closed preflight against the frozen
preregistration, then the SINGLE prospective diagnostic run: parity tests,
fresh synthetic cases (exact / pose-perturbed / mesh-perturbed), and the two
retained captures on bake views only. No tuning, no retries after freeze.

Usage:
  python tools/w73_evaluate.py --root D:/ARCMesh/W73-diag-20261212 \
      --out-root D:/ARCMesh/W73-diag-20261212/results [--preflight-only]
Exit: 0 run completed (classification reported either way), 2 abort.
"""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import w73_diag as D  # noqa: E402

W29 = "D:/ARCMesh/W29-topology-admission-20261211"
CAPTURES = [
    {
        "capture": "ordinary",
        "ply": "D:/ARCMesh/W66-prospective-20261212/results/arms/ordinary/whole512_cand.ply",
        "expected_ply_sha256": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
        "model": f"{W29}/runs/eval-ordinary-ring24/native/align",
        "images": f"{W29}/controls/ordinary-ring24/input/images",
        "glb": "D:/ARCMesh/W72-prospective-20261212/results/ordinary/ordinary.glb",
        "expected_glb_sha256": "d69671df4e4220f004d8491a382eb54a54793b27b4b8b8d3a2040208c2262047",
        "heldout": ["view-005.png", "view-013.png", "view-021.png"],
        "bake_count": 21,
    },
    {
        "capture": "thin-gap",
        "ply": "D:/ARCMesh/W66-prospective-20261212/results/arms/thingap/whole512_cand.ply",
        "expected_ply_sha256": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        "model": f"{W29}/runs/eval-thin-gap-small-part-32/native/align",
        "images": f"{W29}/controls/thin-gap-small-part-32/input/images",
        "glb": "D:/ARCMesh/W72-prospective-20261212/results/thin-gap/thin-gap.glb",
        "expected_glb_sha256": "32af5e029ea0ee76078ce6bf671b4f620e8fc437c7b8a50a27c225b0601f3fae",
        "heldout": ["view-006.png", "view-017.png", "view-027.png"],
        "bake_count": 29,
    },
]
SYNTH = {"seed": 73123, "cells_per_unit": 18.0, "size": 512, "views": 12}
POSE_OMEGA = (0.0012, -0.0009, 0.0006)       # rad, camera-frame
POSE_DT = (0.002, -0.0015, 0.003)            # world units
MESH_AMP1, MESH_AMP2 = 0.006, 0.003

PROD_SOURCES = [
    "src/geometry/camera.h", "src/geometry/camera.cpp",
    "src/geometry/raster.h", "src/geometry/raster.cpp",
    "src/geometry/bake.h", "src/geometry/bake.cpp",
    "src/geometry/texture.h", "src/geometry/metrics.h",
    "src/geometry/metrics.cpp", "src/geometry/glb.cpp",
    "src/colmap/model.h", "src/colmap/model.cpp",
    "src/app/dense_common.h",
]
W73_TOOLS = ["tools/w73_diag.py", "tools/w73_make_synthetic.py",
             "tools/w73_freeze.py", "tools/w73_evaluate.py",
             "tools/w73_test.py"]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def key_for(path):
    path = Path(path)
    try:
        return path.resolve().relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def required_files(root):
    files = {}

    def add(p):
        p = Path(p)
        files[key_for(p)] = p

    for rel in W73_TOOLS + PROD_SOURCES:
        add(REPO / rel)
    add(REPO / "Docs/07_validation/w73_preregistration.md")
    for cap in CAPTURES:
        add(cap["ply"])
        add(cap["glb"])
        add(Path(cap["model"]) / "cameras.txt")
        add(Path(cap["model"]) / "images.txt")
        names = sorted(p.name for p in Path(cap["images"]).iterdir()
                       if p.is_file())
        held = set(cap["heldout"])
        assert held <= set(names), f"{cap['capture']} heldout names not in listing"
        for n in names:
            if n not in held:
                add(Path(cap["images"]) / n)
    return files


def expected_config(root):
    return {
        "root": Path(root).as_posix(),
        "captures": CAPTURES,
        "synthetic": SYNTH,
        "pose_omega": list(POSE_OMEGA),
        "pose_dt": list(POSE_DT),
        "mesh_amp": [MESH_AMP1, MESH_AMP2],
        "diag_constants": {
            "STRIDE": D.STRIDE, "GRID_OFFSET": D.GRID_OFFSET,
            "BARY_MIN": D.BARY_MIN, "NEIGH_DEPTH_TOL": D.NEIGH_DEPTH_TOL,
            "NEIGH_NORMAL_DOT": D.NEIGH_NORMAL_DOT,
            "PAIRS_PER_TARGET": D.PAIRS_PER_TARGET,
            "SOURCE_MARGIN_PX": D.SOURCE_MARGIN_PX, "OCC_REL": D.OCC_REL,
            "INC_BAKE": D.INC_BAKE, "PATCH_SAMPLES": D.PATCH_SAMPLES,
            "PATCH_MIN": D.PATCH_MIN, "OFFSET_RANGE": D.OFFSET_RANGE,
            "EXPORT_DELTAS": list(D.EXPORT_DELTAS),
            "GRAD_BINS": list(D.GRAD_BINS), "FOOT_BINS": list(D.FOOT_BINS),
            "INC_BINS": list(D.INC_BINS), "RADIUS_BINS": list(D.RADIUS_BINS),
            "RNG_SEED": D.RNG_SEED,
        },
        "thresholds": {
            "parity_identity_mae_max": 0.004,
            "coherent_pair_fraction_min": 0.5,
            "coherent_half_agreement_px_max": 1.0,
            "coherent_cv_reduction_min": 0.15,
            "coherent_random_margin_min": 0.10,
            "sampling_ratio_range": [0.67, 1.5],
            "sampling_coverage_min": 0.80,
            "atlas_ratio_min": 1.5,
            "centre_effect_min": 0.25,
        },
        "commands": [
            "python tools/w73_test.py",
            "python tools/w73_diag.py parity --out <results>/parity.json",
            "python tools/w73_make_synthetic.py --out <root>/synth-prospective "
            "--seed 73123 --cells-per-unit 18 --size 512",
            "python tools/w73_diag.py synthetic ... (exact/pose/mesh cases)",
            "python tools/w73_diag.py retained --capture ordinary|thin-gap ...",
        ],
    }


def preflight(root, out_root):
    problems = []
    details = {}
    out = Path(out_root)
    fresh = (not out.exists()) or (out.is_dir() and not any(out.iterdir()))
    if not fresh:
        return ["results_root_not_fresh"], {}
    prereg_path = Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        return ["prereg_missing"], {}
    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
    if prereg.get("config") != expected_config(root):
        problems.append("config_mismatch")
    required = required_files(root)
    hashes = prereg.get("hashes", {})
    if set(hashes) != set(required):
        problems.append("hash_coverage_mismatch")
        details["omitted"] = sorted(set(required) - set(hashes))[:20]
        details["extra"] = sorted(set(hashes) - set(required))[:20]
    checked = 0
    for key in sorted(set(required) & set(hashes)):
        p = required[key]
        if not p.is_file():
            problems.append("bound_file_missing")
            details.setdefault("missing", []).append(key)
            continue
        if sha256_file(p) != hashes[key]:
            problems.append("hash_mismatch")
            details.setdefault("mismatched", []).append(key)
        checked += 1
    details["checkedFiles"] = checked
    details["expectedFiles"] = len(required)
    # expected retained hashes (W72 report), independent of preregistration
    for cap in CAPTURES:
        if sha256_file(cap["ply"]) != cap["expected_ply_sha256"]:
            problems.append(f"ply_hash_w72_mismatch:{cap['capture']}")
        if sha256_file(cap["glb"]) != cap["expected_glb_sha256"]:
            problems.append(f"glb_hash_w72_mismatch:{cap['capture']}")
    return sorted(set(problems)), details


def exp_rot(omega):
    th = float(np.linalg.norm(omega))
    if th == 0:
        return np.eye(3)
    k = np.array(omega) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def make_pose_case(bundle, out_model):
    """Per-view deterministic pose residuals (frozen formula): view index i
    (sorted by name) gets camera-frame rotation POSE_OMEGA scaled by
    (sin(2.3i+0.7), sin(1.7i+2.1), sin(2.9i+1.3)) and translation POSE_DT
    scaled by (sin(1.3i), cos(2.1i+1), sin(0.7i+2)). Amplitudes ~1 px."""
    cams = D.parse_colmap_model(Path(bundle) / "model")
    pert = []
    for i, name in enumerate(sorted(cams)):
        c = cams[name]
        om = np.array(POSE_OMEGA) * np.array([
            math.sin(2.3 * i + 0.7), math.sin(1.7 * i + 2.1),
            math.sin(2.9 * i + 1.3)])
        dt = np.array(POSE_DT) * np.array([
            math.sin(1.3 * i), math.cos(2.1 * i + 1.0), math.sin(0.7 * i + 2.0)])
        dR = exp_rot(om)
        nc = D.Camera(c.id, c.width, c.height, c.fx, c.fy, c.cx, c.cy,
                      c.k1, c.k2, c.p1, c.p2, c.k3,
                      R=dR @ c.R, t=dR @ c.t + dt, name=name)
        # camera id in COLMAP file is the camera-table id (1); w73 writer
        # keys the table by Camera.id, so keep table id 1 for all views by
        # using a dedicated table id field: store image id separately.
        pert.append(nc)
    # write with table id 1: temporarily set id=1 for table, keep image id in name order
    table = []
    for nc in pert:
        tc = D.Camera(1, nc.width, nc.height, nc.fx, nc.fy, nc.cx, nc.cy,
                      nc.k1, nc.k2, nc.p1, nc.p2, nc.k3, R=nc.R, t=nc.t,
                      name=nc.name)
        tc.id = 1
        # image id must survive: encode by keeping original in a wrapper attr
        tc._image_id = nc.id
        table.append(tc)
    # custom write: images.txt needs original image ids
    model_dir = Path(out_model)
    model_dir.mkdir(parents=True, exist_ok=True)
    by_table = {1: table[0]}
    with open(model_dir / "cameras.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Camera list\n# Number of cameras: 1\n")
        c = by_table[1]
        fh.write(f"1 RADIAL {c.width} {c.height} {c.fx!r} {c.cx + 0.5!r} "
                 f"{c.cy + 0.5!r} {c.k1!r} {c.k2!r}\n")
    with open(model_dir / "images.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Image list\n")
        for tc, nc in zip(table, pert):
            qw, qx, qy, qz = (float(v) for v in D.rot_to_quat(nc.R))
            tx, ty, tz = (float(v) for v in nc.t)
            fh.write(f"{nc.id} {qw!r} {qx!r} {qy!r} {qz!r} "
                     f"{tx!r} {ty!r} {tz!r} 1 {nc.name}\n\n")
    with open(model_dir / "points3D.txt", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Number of points: 0\n")


def make_mesh_case(bundle, out_dir):
    bundle = Path(bundle)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    P, N, F = D.read_ply(bundle / "mesh.ply")
    disp = MESH_AMP1 * np.sin(4 * P[:, 0] + 3 * P[:, 1]) \
        * np.cos(3 * P[:, 2] - 1.0) + MESH_AMP2
    Pp = P + N * disp[:, None]
    D.write_ply(out_dir / "mesh.ply", Pp, N, F)
    Pg, UVg, Fg, tex = D.read_glb(bundle / "synthetic.glb")
    # synthetic GLB vertices == PLY vertices (same generator arrays)
    assert len(Pg) == len(Pp)
    tex_u8 = np.clip(tex * 255.0 + 0.5, 0, 255).astype(np.uint8)
    D.write_glb(out_dir / "synthetic.glb", Pp, UVg, Fg, tex_u8)


def pair_coherence(res):
    """Fraction of offset pairs meeting frozen coherent criteria + medians."""
    rows = []
    for tname, v in res["views"].items():
        for p in v.get("pairs", []):
            o = p.get("offset")
            if not o or o.get("patches", 0) < 8 or "cv_mae_B_at_A" not in o:
                continue
            base = o["base_mae_B"]
            if base is None or base <= 0:
                continue
            cv_red = (base - o["cv_mae_B_at_A"]) / base
            sh_red = (base - o["shuffled_mae_B"]) / base
            rand_red = (base - o["random_mae_B"]) / base if o.get("random_mae_B") is not None else -1.0
            rows.append({"target": tname, "source": p["source"],
                         "baseline_deg": p.get("baseline_deg"),
                         "patches": o["patches"],
                         "half_agreement_px": o["half_agreement_px"],
                         "cv_reduction_B": cv_red,
                         "shuffled_reduction_B": sh_red,
                         "random_reduction_B": rand_red,
                         "median_A": o["median_offset_A"],
                         "patch_std": o.get("patch_offset_std")})
    # Coherent pair: split halves agree, cross-validated offset at the
    # half-A median cuts MAE >=15% on half B, and beats matched-magnitude
    # random offsets by >=10 points. (Shuffled offsets are reported but not
    # used as a gate: for a uniform field shuffling preserves the offset.)
    coh_frac = float(np.mean([1.0 if (r["half_agreement_px"] <= 1.0
                                       and r["cv_reduction_B"] >= 0.15
                                       and r["cv_reduction_B"] >= r["random_reduction_B"] + 0.10)
                               else 0.0 for r in rows])) if rows else None
    return {"pairs": rows, "n_pairs": len(rows), "coherent_fraction": coh_frac,
            "median_cv_reduction": float(np.median(
                [r["cv_reduction_B"] for r in rows])) if rows else None,
            "median_half_agreement": float(np.median(
                [r["half_agreement_px"] for r in rows])) if rows else None}


def gradient_ratios(synth_res, retained_res):
    """Retained/synthetic-exact direct MAE ratio per gradient bin."""
    def bins(res):
        out = {}
        for bucket, d in res.get("strata", {}).items():
            if bucket != "direct:gradient":
                continue
            for k, v in d.items():
                b = int(k.rsplit("bin", 1)[1])
                out[b] = v
        return out
    sb, rb = bins(synth_res), bins(retained_res)
    ratios = {}
    tot_n = sum(v["n"] for v in rb.values()) or 1
    covered = 0
    for b, rv in sorted(rb.items()):
        if b in sb and sb[b].get("mae") and rv.get("mae") is not None:
            ratios[b] = {"ratio": rv["mae"] / sb[b]["mae"],
                         "retained_mae": rv["mae"], "synth_mae": sb[b]["mae"],
                         "retained_n": rv["n"]}
            if 0.67 <= ratios[b]["ratio"] <= 1.5:
                covered += rv["n"]
    return {"ratios": ratios, "sampling_coverage": covered / tot_n}


def classify(synth, retained_by_cap):
    th = expected_config(Path("."))["thresholds"]
    out = {"synthetic_exact_direct_mae": synth["exact"]["pooled"]["direct"].get("mae"),
           "synthetic_exact_exported_prod_mae":
               synth["exact"]["pooled"]["exported_prod"].get("mae"),
           "synthetic_exact_exported_centre0_mae":
               synth["exact"]["pooled"]["exported_centre0"].get("mae")}
    ep = out["synthetic_exact_exported_prod_mae"]
    ec = out["synthetic_exact_exported_centre0_mae"]
    out["synthetic_centre_effect"] = (ep - ec) / ec if (ep and ec) else None
    out["captures"] = {}
    for cap, rr in retained_by_cap.items():
        coh = pair_coherence(rr)
        grat = gradient_ratios(synth["exact"], rr)
        ep_r = rr["pooled"]["exported_prod"].get("mae")
        ec_r = rr["pooled"]["exported_centre0"].get("mae")
        centre_eff = (ep_r - ec_r) / ec_r if (ep_r and ec_r) else None
        matched = rr.get("strata", {}).get("matched:direct_vs_exported", {})
        def find(suffix):
            for k, v in matched.items():
                if k.endswith(suffix):
                    return v.get("mae")
            return None
        m_direct = find(":direct_on_exported_prod")
        m_exp = find(":exported_prod")
        out["captures"][cap] = {
            "direct_mae": rr["pooled"]["direct"].get("mae"),
            "direct_bakevis_mae": rr["pooled"]["direct_bakevis"].get("mae"),
            "exported_prod_mae": ep_r, "exported_centre0_mae": ec_r,
            "exported_culloff_mae": rr["pooled"]["exported_culloff"].get("mae"),
            "centre_effect": centre_eff,
            "matched_direct_mae": m_direct, "matched_exported_mae": m_exp,
            "atlas_ratio": (m_exp / m_direct) if (m_exp and m_direct) else None,
            "coherent_fraction": coh["coherent_fraction"],
            "coherent_pairs": coh["n_pairs"],
            "coherent": bool(coh["coherent_fraction"] is not None
                             and coh["coherent_fraction"] >= th["coherent_pair_fraction_min"]),
            "gradient_ratios": grat,
            "sampling_sufficient": bool(grat["sampling_coverage"] >= th["sampling_coverage_min"]
                                        and not (coh["coherent_fraction"] or 0) >= th["coherent_pair_fraction_min"]),
            "atlas_bottleneck": bool(m_exp and m_direct and (m_exp / m_direct) >= th["atlas_ratio_min"]),
            "centre_material": bool(centre_eff is not None and centre_eff >= th["centre_effect_min"]
                                    and out["synthetic_centre_effect"] is not None
                                    and out["synthetic_centre_effect"] >= th["centre_effect_min"]),
            "identity_mae": rr["pooled"]["identity"].get("mae"),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--preflight-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    out_root = Path(args.out_root)
    problems, details = preflight(root, out_root)
    if problems:
        print("PREFLIGHT-FAIL " + ",".join(sorted(set(problems))))
        print(json.dumps({"problems": sorted(set(problems)), **details},
                         indent=1, sort_keys=True))
        if "results_root_not_fresh" not in problems:
            out_root.mkdir(parents=True, exist_ok=True)
            with open(out_root / "PREFLIGHT_FAILED.json", "w",
                      encoding="utf-8", newline="\n") as fh:
                json.dump({"problems": sorted(set(problems)), **details,
                           "subprocessesLaunchedBeforeFailure": 0},
                          fh, indent=1, sort_keys=True)
                fh.write("\n")
        return 2
    print(f"PREFLIGHT-PASS checked={details.get('checkedFiles')} "
          f"expected={details.get('expectedFiles')} launches=0")
    if args.preflight_only:
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    tmp_root = root / "work" / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    launches = []

    def launch(label, argv, save_stdout=None):
        env = dict(os.environ)
        env["TEMP"] = tmp_root.as_posix()
        env["TMP"] = tmp_root.as_posix()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        t0 = time.time()
        proc = subprocess.run(argv, capture_output=True, text=True, env=env,
                              cwd=str(root))
        el = time.time() - t0
        launches.append({"label": label, "argv": [str(a) for a in argv],
                         "rc": proc.returncode, "seconds": round(el, 3)})
        print(f"[{label}] rc={proc.returncode} {el:.3f}s")
        if save_stdout:
            Path(save_stdout).parent.mkdir(parents=True, exist_ok=True)
            Path(save_stdout).write_text(proc.stdout + "\nSTDERR\n" + proc.stderr,
                                         encoding="utf-8", newline="\n")
        return proc

    py = sys.executable
    results = {}

    def diag_json(label, keys):
        p = out_root / keys
        if not p.is_file():
            raise RuntimeError(f"missing output {p} after {label}")
        return json.loads(p.read_text(encoding="utf-8"))

    wall0 = time.time()
    # parity + unit tests (no retained data)
    proc = launch("test", [py, str(REPO / "tools" / "w73_test.py")],
                  save_stdout=out_root / "test.stdout.txt")
    results["unit_test_rc"] = proc.returncode
    proc = launch("parity", [py, str(REPO / "tools" / "w73_diag.py"), "parity",
                             "--out", str(out_root / "parity.json")],
                  save_stdout=out_root / "parity.stdout.txt")
    results["parity"] = diag_json("parity", "parity.json") \
        if proc.returncode == 0 else {"passed": False, "rc": proc.returncode}

    # fresh synthetic bundle + cases
    bundle = root / "synth-prospective"
    proc = launch("synth-generate",
                  [py, str(REPO / "tools" / "w73_make_synthetic.py"),
                   "--out", str(bundle), "--seed", str(SYNTH["seed"]),
                   "--cells-per-unit", str(SYNTH["cells_per_unit"]),
                   "--size", str(SYNTH["size"]), "--views", str(SYNTH["views"])],
                  save_stdout=out_root / "synth.stdout.txt")
    if proc.returncode != 0:
        raise RuntimeError("synthetic generation failed")
    make_pose_case(bundle, bundle / "model-pose")
    make_mesh_case(bundle, bundle / "meshpert")
    synth = {}
    for case, ply, glb, model in (
            ("exact", bundle / "mesh.ply", bundle / "synthetic.glb",
             bundle / "model"),
            ("pose", bundle / "mesh.ply", bundle / "synthetic.glb",
             bundle / "model-pose"),
            ("mesh", bundle / "meshpert" / "mesh.ply",
             bundle / "meshpert" / "synthetic.glb", bundle / "model")):
        outj = f"synthetic-{case}.json"
        proc = launch(f"synthetic:{case}",
                      [py, str(REPO / "tools" / "w73_diag.py"), "synthetic",
                       "--ply", str(ply), "--glb", str(glb),
                       "--model", str(model),
                       "--images", str(bundle / "images"),
                       "--capture", f"synth-{case}",
                       "--out", str(out_root / outj)],
                      save_stdout=out_root / f"synthetic-{case}.stdout.txt")
        if proc.returncode != 0:
            raise RuntimeError(f"synthetic case {case} failed rc={proc.returncode}")
        synth[case] = diag_json(f"synthetic:{case}", outj)

    retained = {}
    for cap in CAPTURES:
        outj = f"retained-{cap['capture']}.json"
        proc = launch(f"retained:{cap['capture']}",
                      [py, str(REPO / "tools" / "w73_diag.py"), "retained",
                       "--capture", cap["capture"], "--ply", cap["ply"],
                       "--glb", cap["glb"], "--model", cap["model"],
                       "--images", cap["images"],
                       "--out", str(out_root / outj)],
                      save_stdout=out_root / f"retained-{cap['capture']}.stdout.txt")
        if proc.returncode != 0:
            raise RuntimeError(f"retained {cap['capture']} failed rc={proc.returncode}")
        retained[cap["capture"]] = diag_json(f"retained:{cap['capture']}", outj)

    summary = {
        "schema": "w73-evaluation-v1",
        "root": root.as_posix(),
        "preregistrationSha256": sha256_file(root / "PREREGISTRATION.json"),
        "freezeSha256": sha256_file(
            REPO / "Docs/07_validation/w73_preregistration.md"),
        "unit_test_rc": results["unit_test_rc"],
        "parity_passed": results["parity"].get("checks", {}).get("passed"),
        "launches": launches,
        "classification": classify(synth, retained),
        "synthetic_pooled": {k: v["pooled"] for k, v in synth.items()},
        "retained_pooled": {k: v["pooled"] for k, v in retained.items()},
        "notes": [
            "Deterministic interior visible pixels only; denominators are "
            "matched within each reported comparison (see per-capture JSON).",
            "Bake-view self-inclusion: retained mesh/cameras derive from the "
            "same bake RGBs, so direct consistency is optimistic vs held-out.",
            "No held-out image was opened; no correction was applied or tuned.",
        ],
    }
    summary["wallSeconds"] = round(time.time() - wall0, 3)
    slow = max(launches, key=lambda e: e["seconds"]) if launches else None
    summary["slowestLaunch"] = slow
    summary["totalLaunchSeconds"] = round(sum(e["seconds"] for e in launches), 3)
    with open(out_root / "summary.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True); fh.write("\n")
    entries = []
    for path in sorted(out_root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            entries.append((sha256_file(path), path.relative_to(out_root).as_posix()))
    sums = out_root / "SHA256SUMS"
    with open(sums, "w", encoding="utf-8", newline="\n") as fh:
        for d, rel in entries:
            fh.write(f"{d}  {rel}\n")
    print(f"DONE wall={summary['wallSeconds']}s slowest={slow} "
          f"sums={len(entries)} sha256={sha256_file(sums)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
