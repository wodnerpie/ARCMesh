#!/usr/bin/env python3
"""W85 offline feasibility diagnosis (retained dev evidence only).

Reproduces the frozen W84 paired-L0 trimmed-MSE gate on
D:/ARCMesh/W84-devfix2-20261212, decomposes retained bilinear
squared-error mass by stored fp category, computes tight
perfect-error lower bounds, and independently audits every dev
wide-slit opposite-band accepted tap with a fresh raycast.

Inputs are hash-frozen in <evidence-root>/FREEZE.json before the
analysis run; this script refuses any other dev root, any
prospective path, and any freeze mismatch. See
Docs/07_validation/w85_preregistration.md (frozen spec).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

DEV_ROOT = Path("D:/ARCMesh/W84-devfix2-20261212")
EVIDENCE_ROOT = Path("D:/ARCMesh/W85-feasibility-20261212")
VARIANT_NAMES = [
    "plane_sub0_diagA", "plane_sub1_diagA", "plane_sub2_diagA",
    "plane_sub2_diagB", "plane_sub3_diagA", "curved_sub0",
    "curved_sub1", "curved_sub2", "curved_sub3",
]
PART_TABLE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 11, 14, 15, 16]
GATE = 0.60
CAT_NAMES = {0: "NotL0", 1: "Accept", 2: "Border", 3: "NoDepth",
             4: "TapInvalid", 5: "TapBadDepth", 6: "Barrier",
             7: "Uncertain", 8: "FpInput"}
GROUPS = {"accepted": {1}, "mandatory": {2, 3, 4, 5, 8},
          "barrier": {6}, "uncertain": {7}}
TEXBIN_FILES = [
    "texel_world.f64", "texel_component.i8",
    "sine_point_viewl0bil.f32", "sine_point_viewl0conn.f32",
    "sine_point_viewl0fp.f32", "sine_point_viewl0cr.f32",
    "sine_point_viewvalid.u8", "sine_point_viewlevel.u8",
    "sine_point_viewfpcat.u8",
    "diag_covered_index.u32", "diag_anchor.u32", "diag_uv.f32",
    "diag_winners.u32", "diag_cat.u8", "diag_catfp.u8", "diag_valid.u8",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_files():
    """Frozen input set, relative to DEV_ROOT (posix)."""
    files = []
    for v in VARIANT_NAMES:
        files.append(f"geometry/{v}/geometry.json")
        files += [f"results/run-fp/{v}/texbin/{s}" for s in TEXBIN_FILES]
    files += ["results/probe-fp.json", "results/probe-bil.json",
              "results/summary.json"]
    return files


def read_bin(path, dtype, shape):
    arr = np.fromfile(path, dtype=dtype)
    expected = int(np.prod(shape)) if len(shape) else arr.size
    if arr.size != expected:
        raise ValueError(f"{path} has {arr.size} elements, expected {expected}")
    return arr.reshape(shape)


def field_sine(world, params):
    """W84 sine field (formula copied; params from frozen dev geometry)."""
    x, y = world[..., 0], world[..., 1]
    chans = []
    for c in range(3):
        phase = 2.0 * np.pi * (params["sineFx"][c] * x +
                               params["sineFy"][c] * y) + params["sinePhase"][c]
        chans.append(0.5 + params["sineAmp"] * np.sin(phase))
    return np.stack(chans, axis=-1)


def distort_np(n, k1, k2, p1, p2):
    x, y = n[..., 0], n[..., 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([xd, yd], axis=-1)


def undistort_np(distorted, k1, k2, p1, p2):
    n = np.array(distorted, dtype=np.float64, copy=True)
    eps = 1e-6
    for _ in range(60):
        f = distort_np(n, k1, k2, p1, p2)
        ex = n.copy(); ex[..., 0] += eps
        ey = n.copy(); ey[..., 1] += eps
        fx = distort_np(ex, k1, k2, p1, p2)
        fy = distort_np(ey, k1, k2, p1, p2)
        j00 = (fx[..., 0] - f[..., 0]) / eps
        j10 = (fx[..., 1] - f[..., 1]) / eps
        j01 = (fy[..., 0] - f[..., 0]) / eps
        j11 = (fy[..., 1] - f[..., 1]) / eps
        det = j00 * j11 - j01 * j10
        rx = f[..., 0] - distorted[..., 0]
        ry = f[..., 1] - distorted[..., 1]
        stepx = (rx * j11 - ry * j01) / det
        stepy = (ry * j00 - rx * j10) / det
        n[..., 0] -= stepx
        n[..., 1] -= stepy
        if np.max(np.abs(stepx) + np.abs(stepy)) < 1e-13:
            break
    return n


def project_points(cam, points):
    points = np.asarray(points, dtype=np.float64)
    rotation = np.array(cam["rotation"], dtype=np.float64).reshape(3, 3)
    center = np.array(cam["center"], dtype=np.float64)
    pc = (points - center) @ rotation.T
    z = pc[:, 2]
    nd = np.stack([pc[:, 0] / z, pc[:, 1] / z], axis=-1)
    if int(cam["model"]) == 1 and (cam["k1"] or cam["k2"] or cam["p1"] or cam["p2"]):
        nd = distort_np(nd, cam["k1"], cam["k2"], cam["p1"], cam["p2"])
    u = nd[:, 0] * cam["fx"] + cam["cx"]
    v = nd[:, 1] * cam["fy"] + cam["cy"]
    return np.stack([u, v], axis=-1), z


def raycast_points(cam, positions, tris, uv_points):
    """Moller-Trumbore nearest hits (W84 oracle thresholds)."""
    positions = np.asarray(positions, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)
    uv_points = np.asarray(uv_points, dtype=np.float64)
    distorted = np.stack([(uv_points[:, 0] - cam["cx"]) / cam["fx"],
                          (uv_points[:, 1] - cam["cy"]) / cam["fy"]], axis=-1)
    if int(cam["model"]) == 1 and (cam["k1"] or cam["k2"] or cam["p1"] or cam["p2"]):
        nd = undistort_np(distorted, cam["k1"], cam["k2"], cam["p1"], cam["p2"])
    else:
        nd = distorted
    dirs_cam = np.stack([nd[:, 0], nd[:, 1], np.ones(len(nd))], axis=-1)
    rotation = np.array(cam["rotation"], dtype=np.float64).reshape(3, 3)
    origin = np.array(cam["center"], dtype=np.float64)
    dirs = dirs_cam @ rotation
    v0 = positions[tris[:, 0]]
    e1 = positions[tris[:, 1]] - v0
    e2 = positions[tris[:, 2]] - v0
    hit_tri = np.full(len(dirs), -1, dtype=np.int64)
    chunk = 128
    for start in range(0, len(dirs), chunk):
        d = dirs[start:start + chunk]
        pvec = np.cross(d[:, None, :], e2[None, :, :])
        det = np.einsum("ij,pij->pi", e1, pvec)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = np.where(np.abs(det) > 1e-14,
                           1.0 / np.where(det == 0, 1.0, det), 0.0)
        tvec = origin[None, None, :] - v0[None, :, :]
        u = np.einsum("pij,pij->pi", tvec, pvec) * inv
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.einsum("pj,pij->pi", d, qvec) * inv
        s = np.einsum("ij,pij->pi", e2, qvec) * inv
        valid = (np.abs(det) > 1e-14) & (u >= -1e-12) & (u <= 1.0 + 1e-12) & \
                (v >= -1e-12) & (u + v <= 1.0 + 1e-12) & (s > 1e-9)
        s_valid = np.where(valid, s, np.inf)
        best = np.argmin(s_valid, axis=1)
        best_s = s_valid[np.arange(len(d)), best]
        ok = np.isfinite(best_s)
        idx = np.arange(start, start + len(d))[ok]
        hit_tri[idx] = best[ok]
    return hit_tri


def tri_component_array(mesh):
    comp = np.full(len(mesh["triangleIndices"]), -1, dtype=np.int64)
    for ci, c in enumerate(mesh["components"]):
        comp[c["triFirst"]:c["triFirst"] + c["triCount"]] = ci
    return comp


def classify_segment(hitparts, apart, wpart, bridge):
    """Frozen W84 oracle rule on interior samples. Returns class str."""
    interior = list(hitparts[1:-1])
    if any(p == -1 for p in interior):
        return "CROSS_UNCOVERED"
    allowed = {apart, wpart}
    if bridge is not None:
        allowed.add(bridge)
    if any(p not in allowed for p in interior):
        return "CROSS_THIRD"
    if bridge is not None and apart != wpart:
        seq = []
        for p in interior:
            if not seq or seq[-1] != p:
                seq.append(p)
        for a, b in zip(seq, seq[1:]):
            if {a, b} == {apart, wpart}:
                return "CROSS_DIRECT"
    if bridge is not None and bridge in interior:
        return "CONTINUOUS_BRIDGE"
    return "CONTINUOUS_NO_BRIDGE_INTERIOR"


def group_of(code):
    code = int(code)
    for name, codes in GROUPS.items():
        if code in codes:
            return name
    return "unknown"


def trimmed_ratio(eb, ef):
    """W84 _ratio: inf on empty/zero denominator (no crash)."""
    eb = np.asarray(eb, dtype=np.float64)
    ef = np.asarray(ef, dtype=np.float64)
    if eb.size == 0 or float(np.mean(eb)) <= 0:
        return float("inf")
    return float(np.mean(ef) / np.mean(eb))


def verify_freeze(evidence_root):
    freeze_path = Path(evidence_root) / "FREEZE.json"
    if not freeze_path.is_file():
        raise SystemExit(f"ABORT missing freeze file {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    problems = []
    for rel, want in freeze.get("code", {}).items():
        p = Path(rel)
        if not p.is_file() or sha256_file(p) != want:
            problems.append(f"code {rel}")
    frozen_inputs = set(freeze.get("inputs", {}))
    want_inputs = set(input_files())
    if frozen_inputs != want_inputs:
        problems.append("input set differs from frozen set")
    for rel in sorted(frozen_inputs & want_inputs):
        p = DEV_ROOT / rel
        if not p.is_file() or sha256_file(p) != freeze["inputs"][rel]:
            problems.append(f"input {rel}")
    if problems:
        raise SystemExit("ABORT freeze mismatch: " + "; ".join(problems[:10]))
    return freeze


def load_variant_errors(vname, geom, params):
    texbin = DEV_ROOT / "results" / "run-fp" / vname / "texbin"
    nviews = len(geom["bakeCameras"])
    ntex = geom["atlas"]["width"] * geom["atlas"]["height"]
    tw = read_bin(texbin / "texel_world.f64", np.float64, (ntex, 3))
    tc = read_bin(texbin / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
    analytic = field_sine(tw, params)
    tiled = np.tile(analytic, (nviews, 1))
    errs = {}
    for kern, suffix in (("bil", "viewl0bil"), ("conn", "viewl0conn"),
                         ("fp", "viewl0fp"), ("cr", "viewl0cr")):
        arr = read_bin(texbin / f"sine_point_{suffix}.f32", np.float32,
                       (nviews * ntex, 3)).astype(np.float64)
        errs[kern] = np.mean((arr - tiled) ** 2, axis=1)
    valid = read_bin(texbin / "sine_point_viewvalid.u8", np.uint8,
                     (nviews * ntex,)) != 0
    level = read_bin(texbin / "sine_point_viewlevel.u8", np.uint8,
                     (nviews * ntex,))
    cats = read_bin(texbin / "sine_point_viewfpcat.u8", np.uint8,
                    (nviews * ntex,))
    comp_tiled = np.tile(tc, nviews)
    cand = valid & (level == 0) & (comp_tiled == 0)
    views = np.repeat(np.arange(nviews), ntex)[cand]
    out = {k: v[cand] for k, v in errs.items()}
    out["cats"] = cats[cand].astype(np.int64)
    out["views"] = views.astype(np.int64)
    return out


def decompose():
    t0 = time.perf_counter()
    geoms, params0 = {}, None
    for v in VARIANT_NAMES:
        g = json.loads((DEV_ROOT / "geometry" / v / "geometry.json")
                       .read_text(encoding="utf-8"))
        geoms[v] = g
        if params0 is None:
            params0 = g["params"]
        else:
            for k in ("sineFx", "sineFy", "sinePhase", "sineAmp"):
                if g["params"][k] != params0[k]:
                    raise SystemExit(f"ABORT sine params differ in {v}")
    per_var = {}
    for v in VARIANT_NAMES:
        per_var[v] = load_variant_errors(v, geoms[v], params0)
    eb = np.concatenate([per_var[v]["bil"] for v in VARIANT_NAMES])
    thr = float(np.quantile(eb, 0.95)) if eb.size else 0.0

    def decomp(bl, fl, cl, crl, cats):
        keep = bl <= thr
        total_b = float(np.sum(bl[keep]))
        total_f = float(np.sum(fl[keep]))
        groups = {}
        counts = {}
        for code in sorted(set(int(c) for c in cats[keep])) if np.any(keep) else []:
            m = keep & (cats == code)
            counts[str(code)] = int(np.count_nonzero(m))
            groups.setdefault(group_of(code), {"count": 0, "bilMass": 0.0, "fpMass": 0.0})
            g = groups[group_of(code)]
            g["count"] += int(np.count_nonzero(m))
            g["bilMass"] += float(np.sum(bl[m]))
            g["fpMass"] += float(np.sum(fl[m]))
        if total_b > 0:
            for g in groups.values():
                g["bilShare"] = g["bilMass"] / total_b
                g["fpMassShareOfBil"] = g["fpMass"] / total_b
        acc_m = keep & np.isin(cats, list(GROUPS["accepted"]))
        fb_m = keep & ~np.isin(cats, list(GROUPS["accepted"]))
        return {
            "candidates": int(bl.size), "retained": int(np.count_nonzero(keep)),
            "bilMassRetained": total_b, "fpMassRetained": total_f,
            "connMassRetained": float(np.sum(cl[keep])),
            "crMassRetained": float(np.sum(crl[keep])),
            "ratioFp": (total_f / total_b if total_b > 0 else float("inf")),
            "ratioConn": (float(np.sum(cl[keep])) / total_b if total_b > 0
                          else float("inf")),
            "ratioCrUnconditional": (float(np.sum(crl[keep])) / total_b
                                     if total_b > 0 else float("inf")),
            "groups": groups, "catCountsRetained": counts,
            "catCountsAll": {str(int(c)): int(np.count_nonzero(cats == c))
                             for c in sorted(set(int(x) for x in cats))},
            "fallbackMaxAbsErrDiff": float(np.max(np.abs(fl[fb_m] - bl[fb_m])))
            if np.any(fb_m) else 0.0,
            "acceptedMaxAbsErrDiffVsCr": float(np.max(np.abs(fl[acc_m] - crl[acc_m])))
            if np.any(acc_m) else 0.0,
        }

    pooled = decomp(eb,
                    np.concatenate([per_var[v]["fp"] for v in VARIANT_NAMES]),
                    np.concatenate([per_var[v]["conn"] for v in VARIANT_NAMES]),
                    np.concatenate([per_var[v]["cr"] for v in VARIANT_NAMES]),
                    np.concatenate([per_var[v]["cats"] for v in VARIANT_NAMES]))
    per_variant, per_view = {}, {}
    for v in VARIANT_NAMES:
        d = per_var[v]
        per_variant[v] = decomp(d["bil"], d["fp"], d["conn"], d["cr"], d["cats"])
        per_view[v] = {}
        for vi in range(len(geoms[v]["bakeCameras"])):
            m = d["views"] == vi
            per_view[v][str(vi)] = decomp(d["bil"][m], d["fp"][m],
                                          d["conn"][m], d["cr"][m],
                                          d["cats"][m])
    # Bounds on the pooled retained set.
    cats_all = np.concatenate([per_var[v]["cats"] for v in VARIANT_NAMES])
    cr_all = np.concatenate([per_var[v]["cr"] for v in VARIANT_NAMES])
    keep = eb <= thr
    total_b = pooled["bilMassRetained"]
    def mass(codes):
        m = keep & np.isin(cats_all, list(codes))
        return float(np.sum(eb[m]))
    b_acc = mass(GROUPS["accepted"])
    lb1 = (total_b - b_acc) / total_b if total_b > 0 else float("inf")
    m_mand = keep & np.isin(cats_all, list(GROUPS["mandatory"]))
    known = np.isin(cats_all, [1, 2, 3, 4, 5, 6, 7, 8])
    m_unk = keep & ~known
    lb2 = (float(np.sum(eb[m_mand])) + float(np.sum(eb[m_unk]))) / total_b \
        if total_b > 0 else float("inf")
    rec_m = keep & np.isin(cats_all, [1, 6, 7])
    r_cr_allvalid = (float(np.sum(eb[keep & ~rec_m])) +
                     float(np.sum(cr_all[rec_m]))) / total_b \
        if total_b > 0 else float("inf")
    bounds = {
        "gate": GATE, "LB1_perfectAccepted": lb1,
        "LB2_perfectAllValidTap": lb2,
        "LB2_codeNote": "mandatory {2,3,4,5,8} + unknown codes; "
                        "recoverable = accepted+barrier+uncertain",
        "R_cr_allvalid": r_cr_allvalid,
        "R_achieved": pooled["ratioFp"],
        "unknownRetainedCount": int(np.count_nonzero(m_unk)),
        "unknownRetainedBilMass": float(np.sum(eb[m_unk])),
        "decisionPark": bool(lb2 > GATE),
    }
    # Cross-check untrimmed counts vs probe-fp fpByComponent[0].
    tol = 0
    cross = {}
    with open(DEV_ROOT / "results" / "probe-fp.json", encoding="utf-8") as f:
        probe = json.load(f)
    by_var = {e["variantName"]: e for e in probe["variants"]}
    key_of = {1: "accepted", 2: "fallbackBorder", 3: "fallbackNoDepth",
              4: "fallbackTapInvalid", 5: "fallbackTapBadDepth",
              6: "fallbackBarrier", 7: "fallbackUncertain",
              8: "fallbackFpInput"}
    for v in VARIANT_NAMES:
        row = by_var[v]["patterns"]["sine"]["sources"]["point"]["fpByComponent"][0]
        got = per_variant[v]["catCountsAll"]
        ok = int(got.get("1", 0)) == row["accepted"] and \
            int(per_var[v]["cats"].size) == row["l0"]
        for code, kk in key_of.items():
            if code == 1:
                continue
            if int(got.get(str(code), 0)) != row[kk]:
                ok = False
        cross[v] = {"okAllCounts": bool(ok), "l0": row["l0"],
                    "accepted": row["accepted"]}
        tol += 0 if ok else 1
    summary = json.loads((DEV_ROOT / "results" / "summary.json")
                         .read_text(encoding="utf-8"))
    det = summary["diagnostic"]["sine_panel_l0_trimmed_ratio_fp"]["detail"]
    result = {
        "trim": {"threshold": thr, "candidates": int(eb.size),
                 "retained": int(np.count_nonzero(keep)),
                 "expectedThreshold": det["trimThreshold"],
                 "expectedCandidates": det["candidates"],
                 "expectedRatioFp": det["ratio"],
                 "thresholdAbsDiff": abs(thr - det["trimThreshold"]),
                 "ratioFp": pooled["ratioFp"], "ratioConn": pooled["ratioConn"]},
        "pooled": pooled, "perVariant": per_variant, "perVariantView": per_view,
        "bounds": bounds,
        "probeCrosscheck": {"mismatchVariants": tol, "detail": cross},
        "seconds": time.perf_counter() - t0,
    }
    return result, geoms


def wide_audit():
    t0 = time.perf_counter()
    opp_jobs, bridge_jobs = [], []
    cand_counts = {"eligibleDiagRows": 0, "WIDE_OPP": 0, "WIDE_SENT": 0,
                   "bridgeOnlyOrClean": 0,
                   "oppAcceptedFp": 0, "oppAcceptedConn": 0,
                   "oppAcceptedEither": 0,
                   "sentAcceptedFp": 0,
                   "bridgeAcceptedFpCandidates": 0}
    tap_counts = {"oppTapsFpAccepted": 0, "oppTapsConnAccepted": 0,
                  "oppTapsEitherAccepted": 0, "bridgeTapsFpAccepted": 0}
    oracle_subset_tapped = 0
    oracle_variants = {"plane_sub0_diagA", "plane_sub2_diagA", "curved_sub3"}
    per_variant = {}
    for v in VARIANT_NAMES:
        geom = json.loads((DEV_ROOT / "geometry" / v / "geometry.json")
                          .read_text(encoding="utf-8"))
        texbin = DEV_ROOT / "results" / "run-fp" / v / "texbin"
        nviews = len(geom["bakeCameras"])
        cov_idx = np.fromfile(texbin / "diag_covered_index.u32", dtype=np.uint32)
        cov_n = len(cov_idx)
        uv = np.fromfile(texbin / "diag_uv.f32", dtype=np.float32) \
            .reshape(nviews, cov_n, 2).astype(np.float64)
        win = np.fromfile(texbin / "diag_winners.u32", dtype=np.uint32) \
            .reshape(nviews, cov_n, 16)
        cat = np.fromfile(texbin / "diag_cat.u8", dtype=np.uint8) \
            .reshape(nviews, cov_n)
        catfp = np.fromfile(texbin / "diag_catfp.u8", dtype=np.uint8) \
            .reshape(nviews, cov_n)
        valid = np.fromfile(texbin / "diag_valid.u8", dtype=np.uint8) \
            .reshape(nviews, cov_n) != 0
        tc = read_bin(texbin / "texel_component.i8", np.int8,
                      (geom["atlas"]["width"] * geom["atlas"]["height"],)) \
            .astype(np.int64)
        cov_comp = tc[cov_idx.astype(np.int64)]
        compof = tri_component_array(geom["mesh"])
        partmap = np.array(PART_TABLE, dtype=np.int64)
        ntri = len(compof)
        parts = np.full(win.shape, -9, dtype=np.int64)
        okw = win < ntri
        parts[okw] = partmap[compof[win[okw].astype(np.int64)]]
        pv = {"eligible": 0, "opp": 0, "oppFp": 0, "oppConn": 0,
              "bridgeTapsFp": 0}
        for vi in range(nviews):
            sel = valid[vi] & np.isin(cov_comp, [6, 8])
            ois = np.flatnonzero(sel)
            cand_counts["eligibleDiagRows"] += int(ois.size)
            pv["eligible"] += int(ois.size)
            for oi in ois:
                acomp = int(cov_comp[oi])
                opp = 8 if acomp == 6 else 6
                wp = parts[vi, oi]
                has_opp = bool(np.any(wp == opp))
                has_sent = bool(np.any(wp == -9))
                if v in oracle_variants and vi in (0, 1, 2) and \
                        (has_opp or has_sent):
                    oracle_subset_tapped += 1
                fp_acc = int(catfp[vi, oi]) == 1
                cn_acc = int(cat[vi, oi]) == 1
                if has_opp:
                    cand_counts["WIDE_OPP"] += 1
                    pv["opp"] += 1
                    if fp_acc:
                        cand_counts["oppAcceptedFp"] += 1
                        pv["oppFp"] += 1
                    if cn_acc:
                        cand_counts["oppAcceptedConn"] += 1
                        pv["oppConn"] += 1
                    if fp_acc or cn_acc:
                        cand_counts["oppAcceptedEither"] += 1
                elif has_sent:
                    cand_counts["WIDE_SENT"] += 1
                    if fp_acc:
                        cand_counts["sentAcceptedFp"] += 1
                else:
                    cand_counts["bridgeOnlyOrClean"] += 1
                u, vcoord = float(uv[vi, oi, 0]), float(uv[vi, oi, 1])
                camw = int(geom["bakeCameras"][vi]["width"])
                camh = int(geom["bakeCameras"][vi]["height"])
                x0 = int(np.floor(min(max(u, 0.0), camw - 1.0)))
                y0 = int(np.floor(min(max(vcoord, 0.0), camh - 1.0)))
                if has_opp and (fp_acc or cn_acc):
                    for slot in range(16):
                        if int(wp[slot]) == opp:
                            job = {"variant": v, "view": vi, "ordinal": int(oi),
                                   "texel": int(cov_idx[oi]), "slot": slot,
                                   "anchorComp": acomp, "oppPart": opp,
                                   "u": u, "v": vcoord,
                                   "tx": x0 - 1 + (slot % 4),
                                   "ty": y0 - 1 + (slot // 4),
                                   "fpAccepted": bool(fp_acc),
                                   "connAccepted": bool(cn_acc)}
                            opp_jobs.append(job)
                            if fp_acc:
                                tap_counts["oppTapsFpAccepted"] += 1
                            if cn_acc:
                                tap_counts["oppTapsConnAccepted"] += 1
                            tap_counts["oppTapsEitherAccepted"] += 1
                if fp_acc and bool(np.any(wp == 7)):
                    cand_counts["bridgeAcceptedFpCandidates"] += 1
                    for slot in range(16):
                        if int(wp[slot]) == 7:
                            bridge_jobs.append(
                                {"variant": v, "view": vi, "ordinal": int(oi),
                                 "texel": int(cov_idx[oi]), "slot": slot,
                                 "anchorComp": acomp, "oppPart": opp,
                                 "u": u, "v": vcoord,
                                 "tx": x0 - 1 + (slot % 4),
                                 "ty": y0 - 1 + (slot // 4)})
                            tap_counts["bridgeTapsFpAccepted"] += 1
                            pv["bridgeTapsFp"] += 1
        per_variant[v] = pv
    # Raycast classification.
    def classify_jobs(jobs, steps_list, apart_key="anchorComp"):
        if not jobs:
            return []
        results = [None] * len(jobs)
        cache = {}
        groups = {}
        for i, j in enumerate(jobs):
            groups.setdefault((j["variant"], j["view"]), []).append(i)
        for (vname, vi), idxs in groups.items():
            if vname not in cache:
                g = json.loads((DEV_ROOT / "geometry" / vname / "geometry.json")
                               .read_text(encoding="utf-8"))
                pos = np.array(g["mesh"]["positions"], dtype=np.float64)
                tris = np.array(g["mesh"]["triangleIndices"], dtype=np.int64)
                cache[vname] = (g, pos, tris, tri_component_array(g["mesh"]))
            g, pos, tris, compof = cache[vname]
            cam = g["bakeCameras"][vi]
            allpts = pos[tris.reshape(-1)]
            uv_all, zz_all = project_points(cam, allpts)
            uv_tris = uv_all.reshape(-1, 3, 2)
            zz_tris = zz_all.reshape(-1, 3)
            valid_tri = zz_tris > 0
            masked = np.where(valid_tri[:, :, None], uv_tris, np.nan)
            with np.errstate(invalid="ignore"):
                lo = np.nanmin(masked, axis=1)
                hi = np.nanmax(masked, axis=1)
            for steps in steps_list:
                pts = []
                for i in idxs:
                    j = jobs[i]
                    pts += [(j["u"] + (j["tx"] - j["u"]) * (k / (steps - 1)),
                             j["v"] + (j["ty"] - j["v"]) * (k / (steps - 1)))
                            for k in range(steps)]
                pts = np.array(pts, dtype=np.float64)
                plo = pts.min(axis=0) - 2.0
                phi = pts.max(axis=0) + 2.0
                keep = np.any(valid_tri, axis=1) & (lo[:, 0] <= phi[0]) & \
                    (hi[:, 0] >= plo[0]) & (lo[:, 1] <= phi[1]) & \
                    (hi[:, 1] >= plo[1])
                subset = np.flatnonzero(keep)
                hits = raycast_points(cam, pos, tris[subset], pts)
                global_hits = np.where(hits >= 0, subset[np.maximum(hits, 0)], -1)
                hp = np.where(global_hits >= 0,
                              np.array(PART_TABLE, dtype=np.int64)[
                                  compof[np.maximum(global_hits, 0)]], -1)
                for n, i in enumerate(idxs):
                    j = jobs[i]
                    seq = [int(x) for x in hp[n * steps:(n + 1) * steps]]
                    cls = classify_segment(seq, j[apart_key], j["oppPart"], 7)
                    rec = results[i]
                    if rec is None:
                        rec = {"job": {k: j[k] for k in
                                       ("variant", "view", "ordinal", "texel",
                                        "slot", "anchorComp", "oppPart", "tx", "ty")},
                               "bySteps": {}}
                        results[i] = rec
                    rec["bySteps"][str(steps)] = {
                        "class": cls,
                        "endpointAnchorPart": seq[0], "endpointTapPart": seq[-1],
                        "hasBridgeInterior": bool(7 in seq[1:-1]),
                    }
        return results

    opp_results = classify_jobs(opp_jobs, [17, 65, 257])
    # Recheck flipped opposite taps at 1025.
    flipped = []
    for rec in opp_results:
        classes = {r["class"] for r in rec["bySteps"].values()}
        if len(classes) > 1:
            flipped.append(rec)
    if flipped:
        sub = [r["job"] | {"u": next(j["u"] for j in opp_jobs
                                     if j["variant"] == r["job"]["variant"]
                                     and j["view"] == r["job"]["view"]
                                     and j["ordinal"] == r["job"]["ordinal"]
                                     and j["slot"] == r["job"]["slot"]),
                          "v": next(j["v"] for j in opp_jobs
                                     if j["variant"] == r["job"]["variant"]
                                     and j["view"] == r["job"]["view"]
                                     and j["ordinal"] == r["job"]["ordinal"]
                                     and j["slot"] == r["job"]["slot"])}
               for r in flipped]
        extra = classify_jobs(sub, [1025])
        for rec, ex in zip(flipped, extra):
            rec["bySteps"]["1025"] = ex["bySteps"]["1025"]
    bridge_results = classify_jobs(bridge_jobs, [17]) if bridge_jobs else []

    def tally(results):
        out = {}
        for rec in results:
            for steps, r in rec["bySteps"].items():
                out.setdefault(steps, {})
                out[steps][r["class"]] = out[steps].get(r["class"], 0) + 1
        return out

    stability = {"stable": 0, "flipped": 0}
    for rec in opp_results:
        if len({r["class"] for r in rec["bySteps"].values()}) == 1:
            stability["stable"] += 1
        else:
            stability["flipped"] += 1
    return {
        "candidateCounts": cand_counts, "tapCounts": tap_counts,
        "perVariant": per_variant,
        "oracleSubsetTappedOppPlusSent": oracle_subset_tapped,
        "oracleSubsetExpectedTappedPooled": 33060,
        "oppTallyBySteps": tally(opp_results),
        "oppStability": stability,
        "bridgeTally17": tally(bridge_results),
        "oppRecords": opp_results,
        "bridgeCrossRecords": [r for r in bridge_results
                               if any(x["class"].startswith("CROSS")
                                      for x in r["bySteps"].values())],
        "seconds": time.perf_counter() - t0,
    }


def main():
    t_all = time.perf_counter()
    if "prospective" in str(DEV_ROOT).lower():
        raise SystemExit("ABORT prospective root refused")
    freeze = verify_freeze(EVIDENCE_ROOT)
    dec, _geoms = decompose()
    wide = wide_audit()
    out = {
        "meta": {"devRoot": str(DEV_ROOT), "config": "dev",
                 "gate": GATE, "freezeCode": freeze.get("code", {}),
                 "totalSeconds": time.perf_counter() - t_all,
                 "decomposeSeconds": dec["seconds"],
                 "wideAuditSeconds": wide["seconds"]},
        "decomposition": dec, "wideAudit": wide,
    }
    out_path = EVIDENCE_ROOT / "evidence" / "w85_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    b = out["meta"]
    print(f"trim thr={dec['trim']['threshold']!r} "
          f"cands={dec['trim']['candidates']} retained={dec['trim']['retained']}")
    print(f"ratioFp={dec['trim']['ratioFp']!r} ratioConn={dec['trim']['ratioConn']!r}")
    print(f"bounds={dec['bounds']}")
    print(f"wide candidates={wide['candidateCounts']} taps={wide['tapCounts']}")
    print(f"wrote {out_path} total={b['totalSeconds']:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
