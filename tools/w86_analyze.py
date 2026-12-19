#!/usr/bin/env python3
"""W86 offline attribution (retained dev evidence only).

Reproduces the W85 matched candidate population on
D:/ARCMesh/W84-devfix2-20261212, replays the production blend
selection of src/geometry/bake.cpp:930-1014 from stored records
(best view, luminance disagreement, cap, normalised weights
recovered from the stored replicated blend under frozen fit /
uniqueness rules), attributes the mandatory bilinear error mass
through those stages, classifies bilinear 2x2 support from stored
tap winners, and follows determined texels through seam levelling
and the embedded PNG. See Docs/07_validation/w86_preregistration.md
(frozen spec). Refuses any other dev root and any freeze mismatch.
"""
import hashlib
import itertools
import io
import json
import time
from pathlib import Path

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover - environment dependent
    Image = None

DEV_ROOT = Path("D:/ARCMesh/W84-devfix2-20261212")
EVIDENCE_ROOT = Path("D:/ARCMesh/W86-attribution-20261212")
VARIANT_NAMES = [
    "plane_sub0_diagA", "plane_sub1_diagA", "plane_sub2_diagA",
    "plane_sub2_diagB", "plane_sub3_diagA", "curved_sub0",
    "curved_sub1", "curved_sub2", "curved_sub3",
]
GATE = 0.60
COLOUR_TOLERANCE = 0.12
MAX_VIEWS = 3
LUM_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
FIT_TOL = 1e-5
WN_TOL = 1e-6
WEAK_SMIN = 1e-3
LUM_BORDERLINE = 1e-6
GAIN_FIT_TOL = 1e-5
PNG_EXACT_MIN = 0.999
MAND_CODES = {2, 3, 4, 5, 8}
CAT_NAMES = {0: "NotL0", 1: "Accept", 2: "Border", 3: "NoDepth",
             4: "TapInvalid", 5: "TapBadDepth", 6: "Barrier",
             7: "Uncertain", 8: "FpInput"}
FP_TEXBIN = ["texel_world.f64", "texel_component.i8",
             "sine_point_viewvalid.u8", "sine_point_viewlevel.u8",
             "sine_point_viewl0bil.f32", "sine_point_viewfpcat.u8"]
BIL_TEXBIN = ["texel_component.i8", "texel_covered.u8",
              "sine_point_viewvalid.u8", "sine_point_viewlevel.u8",
              "sine_point_viewchosen.f32", "sine_point_viewl0bil.f32",
              "sine_point_viewfpcat.u8", "sine_point_bestview.i32",
              "sine_point_samplecount.u8", "sine_point_replblend.f32",
              "sine_point_replblend_valid.u8", "sine_point_prod.f32",
              "sine_point_prod_valid.u8", "sine_point_prod_gutter.u8",
              "sine_point_prod_sourceview.i32",
              "diag_covered_index.u32", "diag_anchor.u32", "diag_uv.f32",
              "diag_winners.u32", "diag_valid.u8"]
CODE_FILES = ["tools/w86_analyze.py", "tools/w86_test.py",
              "Docs/07_validation/w86_preregistration.md"]
REFERENCE_FILES = ["src/geometry/bake.cpp", "src/geometry/bake.h",
                   "tools/w84_probe.cpp"]
REPO_ROOT = Path(__file__).resolve().parent.parent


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
        files += [f"results/run-fp/{v}/texbin/{s}" for s in FP_TEXBIN]
        files += [f"results/run-bil/{v}/texbin/{s}" for s in BIL_TEXBIN]
        files.append(f"results/run-bil/{v}/w84_{v}_sine_point_prod.glb")
    files += ["results/probe-bil.json", "results/probe-fp.json",
              "results/summary.json"]
    return files


def verify_freeze(evidence_root):
    freeze_path = Path(evidence_root) / "FREEZE.json"
    if not freeze_path.is_file():
        raise SystemExit(f"ABORT missing freeze file {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    problems = []
    for rel, want in freeze.get("code", {}).items():
        p = REPO_ROOT / rel
        if not p.is_file() or sha256_file(p) != want:
            problems.append(f"code {rel}")
    for rel, want in freeze.get("reference", {}).items():
        p = REPO_ROOT / rel
        if not p.is_file() or sha256_file(p) != want:
            problems.append(f"reference {rel}")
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


def read_bin(path, dtype, shape=None):
    arr = np.fromfile(path, dtype=dtype)
    if shape is not None:
        expected = int(np.prod(shape)) if len(shape) else arr.size
        if arr.size != expected:
            raise ValueError(f"{path} has {arr.size} elements, expected {expected}")
        return arr.reshape(shape)
    return arr


def field_sine(world, params):
    """W84/W85 sine field (formula copied; params from frozen geometry)."""
    x, y = world[..., 0], world[..., 1]
    chans = []
    for c in range(3):
        phase = 2.0 * np.pi * (params["sineFx"][c] * x +
                               params["sineFy"][c] * y) + params["sinePhase"][c]
        chans.append(0.5 + params["sineAmp"] * np.sin(phase))
    return np.stack(chans, axis=-1)


def luminance(colours):
    """Linear luminance of colours (..., 3) -> (...)."""
    return np.asarray(colours, dtype=np.float64) @ LUM_WEIGHTS


def fit_weights(colours, target):
    """Solve sum(wn_i c_i) = target, sum(wn) = 1 (frozen method).

    colours: (m, 3) array-like, colours[0] is the anchor.
    Returns dict with wn (list), residual (max abs channel error),
    smin (smallest singular value of the difference matrix; None
    for m == 1) and weak (smin < WEAK_SMIN).
    """
    cols = [tuple(float(x) for x in c) for c in colours]
    tgt = tuple(float(x) for x in target)
    m = len(cols)
    if m == 1:
        resid = max(abs(cols[0][k] - tgt[k]) for k in range(3))
        return {"wn": [1.0], "residual": float(resid), "smin": None,
                "weak": False}
    last = np.array(cols[-1], dtype=np.float64)
    aeq = np.stack([np.array(cols[i], dtype=np.float64) - last
                    for i in range(m - 1)], axis=1)  # (3, m-1)
    rhs = np.array(tgt, dtype=np.float64) - last
    sol, *_ = np.linalg.lstsq(aeq, rhs, rcond=None)
    wn = [float(x) for x in sol] + [float(1.0 - np.sum(sol))]
    pred = np.zeros(3)
    for w, c in zip(wn, cols):
        pred += w * np.array(c)
    resid = float(np.max(np.abs(pred - np.array(tgt))))
    svals = np.linalg.svd(aeq, compute_uv=False)
    smin = float(svals[-1]) if svals.size else 0.0
    return {"wn": wn, "residual": resid, "smin": smin,
            "weak": bool(smin < WEAK_SMIN)}


def fit_passes(fit):
    """Frozen pass rule: residual, non-negativity, anchor maximal."""
    wn = fit["wn"]
    if fit["residual"] > FIT_TOL:
        return False
    if any(w < -WN_TOL for w in wn):
        return False
    if wn and wn[0] < max(wn[1:], default=wn[0]) - WN_TOL:
        return False
    return True


def clip_renormalise(wn):
    clipped = [max(0.0, float(w)) for w in wn]
    total = sum(clipped)
    if total <= 0:
        return clipped
    return [w / total for w in clipped]


def passer_views(cand_views, lums_by_view, best):
    """Production disagreement filter for a given anchor (view order)."""
    best_lum = float(lums_by_view[best])
    out = [best]
    for v in cand_views:
        if v == best:
            continue
        if abs(float(lums_by_view[v]) - best_lum) <= COLOUR_TOLERANCE:
            out.append(v)
    return out


def classify_support(tap_comps16, anchor_comp, fx, fy):
    """Bilinear 2x2 support classification from 4x4 tap components.

    tap_comps16: component per 4x4 slot (-1 sentinel/missing,
    -2 valid triangle with no component, >=0 component id).
    Slots 5,6,9,10 are the bilinear taps with weights
    (1-fx)(1-fy), fx(1-fy), (1-fx)fy, fx*fy.
    Returns dict with activeClass/anyClass in
    {clean, missing, foreign, mixed} and outer-tap flags.
    """
    weights = {5: (1 - fx) * (1 - fy), 6: fx * (1 - fy),
               9: (1 - fx) * fy, 10: fx * fy}

    def cls_of(comp):
        if comp == anchor_comp and anchor_comp >= 0:
            return "clean"
        if comp == -1:
            return "missing"
        return "foreign"

    def combine(classes):
        have_m = "missing" in classes
        have_f = "foreign" in classes
        if have_m and have_f:
            return "mixed"
        if have_m:
            return "missing"
        if have_f:
            return "foreign"
        return "clean"

    active = [cls_of(int(tap_comps16[s])) for s, w in weights.items() if w > 0.0]
    anytap = [cls_of(int(tap_comps16[s])) for s in weights]
    outer = [int(tap_comps16[s]) for s in range(16) if s not in weights]
    return {
        "activeClass": combine(active) if active else "clean",
        "anyClass": combine(anytap),
        "activeWeights": weights,
        "outerMissing": bool(any(c == -1 for c in outer)),
        "outerForeign": bool(any(cls_of(c) == "foreign" for c in outer)),
        "outerClean": bool(all(cls_of(c) == "clean" for c in outer)),
    }


def srgb8_forward(lin):
    """linearToSrgb8 (src/image/color.cpp) for an array of linear values."""
    v = np.clip(np.asarray(lin, dtype=np.float64), 0.0, 1.0)
    enc = np.where(v <= 0.0031308, v * 12.92,
                   1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    return np.clip(np.floor(enc * 255.0 + 0.5), 0, 255).astype(np.uint8)


def srgb_inverse8(u8):
    """Inverse of the sRGB electro-optical transfer (8-bit codes)."""
    c = np.asarray(u8, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92,
                    np.power((c + 0.055) / 1.055, 2.4))


def fit_gain(repl, prod):
    """Per-row scalar gain prod ~= g*repl. Returns (g, maxresid) arrays."""
    repl = np.asarray(repl, dtype=np.float64)
    prod = np.asarray(prod, dtype=np.float64)
    denom = np.sum(repl * repl, axis=1)
    gain = np.ones(repl.shape[0])
    ok = denom > 0
    gain[ok] = np.sum(repl[ok] * prod[ok], axis=1) / denom[ok]
    resid = np.max(np.abs(prod - gain[:, None] * repl), axis=1) if repl.size else np.zeros(0)
    return gain, resid


def decode_glb_png(path):
    """Extract and decode the embedded PNG of a GLB (first image)."""
    data = Path(path).read_bytes()
    if len(data) < 20 or data[0:4] != b"glTF":
        raise ValueError(f"{path} is not a GLB")
    import struct
    clen0, _ctype0 = struct.unpack_from("<II", data, 12)
    js = json.loads(data[20:20 + clen0].decode("utf-8"))
    bin_start = 20 + clen0 + 8
    images = js.get("images") or []
    if not images:
        raise ValueError("GLB has no images")
    view = js["bufferViews"][int(images[0]["bufferView"])]
    off = bin_start + int(view.get("byteOffset", 0))
    png_bytes = data[off:off + int(view["byteLength"])]
    if Image is None:
        raise RuntimeError("PIL unavailable")
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return np.asarray(img)


def add_mass(table, key, count, mass):
    k = "|".join(str(x) for x in key)
    entry = table.setdefault(k, {"count": 0, "ebMass": 0.0})
    entry["count"] += int(count)
    entry["ebMass"] += float(mass)


def ratio(num, den):
    return float(num / den) if den > 0 else float("inf")


def tri_component_array(mesh):
    comp = np.full(len(mesh["triangleIndices"]), -1, dtype=np.int64)
    for ci, c in enumerate(mesh["components"]):
        comp[c["triFirst"]:c["triFirst"] + c["triCount"]] = ci
    return comp


def dig(obj, *keys):
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def main():
    t_all = time.perf_counter()
    if "prospective" in str(DEV_ROOT).lower():
        raise SystemExit("ABORT prospective root refused")
    freeze = verify_freeze(EVIDENCE_ROOT)
    timings = {}

    # ---- Phase A: matched candidates (run-fp), pooled trim (W85). ----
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
    cand = {}  # v -> dict of per-candidate arrays (run-fp population)
    for v in VARIANT_NAMES:
        g = geoms[v]
        nviews = len(g["bakeCameras"])
        ntex = g["atlas"]["width"] * g["atlas"]["height"]
        texbin = DEV_ROOT / "results" / "run-fp" / v / "texbin"
        tw = read_bin(texbin / "texel_world.f64", np.float64, (ntex, 3))
        tc = read_bin(texbin / "texel_component.i8", np.int8, (ntex,)).astype(np.int64)
        analytic = field_sine(tw, params0)
        tiled = np.tile(analytic, (nviews, 1))
        bil = read_bin(texbin / "sine_point_viewl0bil.f32", np.float32,
                       (nviews * ntex, 3)).astype(np.float64)
        eb_all = np.mean((bil - tiled) ** 2, axis=1)
        valid = read_bin(texbin / "sine_point_viewvalid.u8", np.uint8,
                         (nviews * ntex,)) != 0
        level = read_bin(texbin / "sine_point_viewlevel.u8", np.uint8,
                         (nviews * ntex,))
        cats = read_bin(texbin / "sine_point_viewfpcat.u8", np.uint8,
                        (nviews * ntex,))
        comp_tiled = np.tile(tc, nviews)
        mask = valid & (level == 0) & (comp_tiled == 0)
        idx = np.flatnonzero(mask)
        cand[v] = {
            "texel": (idx % ntex).astype(np.int64),
            "view": (idx // ntex).astype(np.int64),
            "eb": eb_all[idx],
            "cat": cats[idx].astype(np.int64),
            "nviews": nviews, "ntex": ntex,
        }
    eb_pool = np.concatenate([cand[v]["eb"] for v in VARIANT_NAMES])
    thr = float(np.quantile(eb_pool, 0.95)) if eb_pool.size else 0.0
    summary = json.loads((DEV_ROOT / "results" / "summary.json")
                         .read_text(encoding="utf-8"))
    det = summary["diagnostic"]["sine_panel_l0_trimmed_ratio_fp"]["detail"]
    if det["candidates"] != int(eb_pool.size) or abs(det["trimThreshold"] - thr) != 0.0:
        raise SystemExit(
            f"ABORT trim reproduction mismatch: candidates {eb_pool.size} vs "
            f"{det['candidates']}, thr {thr!r} vs {det['trimThreshold']!r}")
    for v in VARIANT_NAMES:
        cand[v]["keep"] = cand[v]["eb"] <= thr
    timings["phaseA_seconds"] = time.perf_counter() - t0

    probe_bil = json.loads((DEV_ROOT / "results" / "probe-bil.json")
                           .read_text(encoding="utf-8"))
    probe_by_var = {e["variantName"]: e for e in probe_bil.get("variants", [])}

    pooled_stage = {"trimmed": {}, "untrimmed": {}}
    pooled_stage_allcats = {"trimmed": {}, "untrimmed": {}}
    pooled_support = {"trimmed": {}, "untrimmed": {}}
    pooled_support_any = {"trimmed": {}, "untrimmed": {}}
    pooled_support_sub = {"trimmed": {}, "untrimmed": {}}
    pooled_support_stage = {"trimmed": {}, "untrimmed": {}}
    per_variant = {}

    # Decision-component accumulators.
    agg = {
        "mandatoryMassTrimmed": 0.0, "mandatoryMassUntrimmed": 0.0,
        "discardedMassTrimmed": 0.0, "anchorMassTrimmed": 0.0,
        "detCoverageMassTrimmed": 0.0, "detCoverageMassUntrimmed": 0.0,
    }

    def det_bucket():
        return {"texels": 0, "net": 0.0, "M2": 0.0, "O2": 0.0, "X": 0.0,
                "gross": 0.0, "WMAND": 0.0, "mandGross": 0.0,
                "avoidableWMAND": 0.0, "mandAcceptedTexels": 0,
                "altAcceptTexels": 0}
    buckets = {"detTrim": det_bucket(), "detUntrim": det_bucket(),
               "strongTrim": det_bucket(), "strongUntrim": det_bucket()}
    amb_bounds = {"trim": {"WMAND": [0.0, 0.0], "M2": [0.0, 0.0], "texels": 0},
                  "untrim": {"WMAND": [0.0, 0.0], "M2": [0.0, 0.0], "texels": 0}}
    unresolved_counts = {"texels": 0, "candMassTrimmed": 0.0,
                         "candMassUntrimmed": 0.0, "boundTrim": 0.0,
                         "boundUntrim": 0.0}
    net_all = {"trim": 0.0, "untrim": 0.0,
               "trimTexels": 0, "untrimTexels": 0}

    timings["phaseB_seconds_total"] = 0.0
    slowest_variant = 0.0

    for v in VARIANT_NAMES:
        tv0 = time.perf_counter()
        g = geoms[v]
        nviews = cand[v]["nviews"]
        ntex = cand[v]["ntex"]
        width, height = g["atlas"]["width"], g["atlas"]["height"]
        texbin_b = DEV_ROOT / "results" / "run-bil" / v / "texbin"
        texbin_f = DEV_ROOT / "results" / "run-fp" / v / "texbin"

        # Cross-run equality (whole arrays, frozen fields).
        cross = {}
        for fname, dtype in (("sine_point_viewvalid.u8", np.uint8),
                             ("sine_point_viewlevel.u8", np.uint8),
                             ("sine_point_viewfpcat.u8", np.uint8)):
            a = read_bin(texbin_f / fname, dtype)
            b = read_bin(texbin_b / fname, dtype)
            cross[fname] = int(np.count_nonzero(a != b))
        comp_f = read_bin(texbin_f / "texel_component.i8", np.int8)
        comp_b = read_bin(texbin_b / "texel_component.i8", np.int8)
        cross["texel_component.i8"] = int(np.count_nonzero(comp_f != comp_b))
        bil_f = read_bin(texbin_f / "sine_point_viewl0bil.f32", np.float32)
        bil_b = read_bin(texbin_b / "sine_point_viewl0bil.f32", np.float32)
        cross["sine_point_viewl0bil_nonzero"] = int(
            np.count_nonzero(bil_f != bil_b))
        cross["sine_point_viewl0bil_maxAbsDiff"] = float(
            np.max(np.abs(bil_f.astype(np.float64) - bil_b.astype(np.float64)))) \
            if bil_f.size else 0.0
        del bil_f, bil_b, comp_f, comp_b

        valid_b = read_bin(texbin_b / "sine_point_viewvalid.u8", np.uint8,
                           (nviews, ntex)) != 0
        level_b = read_bin(texbin_b / "sine_point_viewlevel.u8", np.uint8,
                           (nviews, ntex))
        fpcat_b = read_bin(texbin_b / "sine_point_viewfpcat.u8", np.uint8,
                           (nviews, ntex))
        chosen = read_bin(texbin_b / "sine_point_viewchosen.f32", np.float32,
                          (nviews, ntex, 3)).astype(np.float64)
        l0bil_b = read_bin(texbin_b / "sine_point_viewl0bil.f32", np.float32,
                           (nviews, ntex, 3)).astype(np.float64)
        bestview = read_bin(texbin_b / "sine_point_bestview.i32", np.int32, (ntex,))
        samplecount = read_bin(texbin_b / "sine_point_samplecount.u8", np.uint8, (ntex,))
        repl = read_bin(texbin_b / "sine_point_replblend.f32", np.float32,
                        (ntex, 3)).astype(np.float64)
        repl_valid = read_bin(texbin_b / "sine_point_replblend_valid.u8",
                              np.uint8, (ntex,)) != 0
        prod = read_bin(texbin_b / "sine_point_prod.f32", np.float32,
                        (ntex, 3)).astype(np.float64)
        prod_valid = read_bin(texbin_b / "sine_point_prod_valid.u8",
                              np.uint8, (ntex,)) != 0
        prod_gutter = read_bin(texbin_b / "sine_point_prod_gutter.u8",
                               np.uint8, (ntex,)) != 0
        prod_source = read_bin(texbin_b / "sine_point_prod_sourceview.i32",
                               np.int32, (ntex,))
        lum_all = luminance(chosen)  # (nviews, ntex)

        # texel_world is frozen via the run-fp texbin (single source).
        world = read_bin(texbin_f / "texel_world.f64", np.float64, (ntex, 3))
        analytic = field_sine(world, params0)
        comp_tex = read_bin(texbin_b / "texel_component.i8", np.int8,
                            (ntex,)).astype(np.int64)
        covered = read_bin(texbin_b / "texel_covered.u8", np.uint8, (ntex,)) != 0

        # Diag records.
        cov_idx = read_bin(texbin_b / "diag_covered_index.u32", np.uint32)
        ncov = int(cov_idx.size)
        diag_uv = read_bin(texbin_b / "diag_uv.f32", np.float32,
                           (nviews, ncov, 2)).astype(np.float64)
        diag_win = read_bin(texbin_b / "diag_winners.u32", np.uint32,
                            (nviews, ncov, 16))
        diag_anchor = read_bin(texbin_b / "diag_anchor.u32", np.uint32)
        diag_valid = read_bin(texbin_b / "diag_valid.u8", np.uint8,
                              (nviews, ncov)) != 0
        ordinal = np.full(ntex, -1, dtype=np.int64)
        ordinal[cov_idx.astype(np.int64)] = np.arange(ncov)
        tri_comp = tri_component_array(g["mesh"])
        ntri = int(tri_comp.size)

        cam_dims = [(int(c["width"]), int(c["height"])) for c in g["bakeCameras"]]

        cands_v = cand[v]
        texel_to_cands = {}
        for ci in range(cands_v["texel"].size):
            texel_to_cands.setdefault(int(cands_v["texel"][ci]), []).append(ci)
        matched_texels = sorted(texel_to_cands.keys())
        stages = [None] * int(cands_v["texel"].size)
        cand_inall = np.zeros(cands_v["texel"].size, dtype=bool)
        cand_inany = np.zeros(cands_v["texel"].size, dtype=bool)

        var_stage = {"trimmed": {}, "untrimmed": {}}
        var_stage_all = {"trimmed": {}, "untrimmed": {}}
        var_support = {"trimmed": {}, "untrimmed": {}}
        var_support_stage = {"trimmed": {}, "untrimmed": {}}
        fit_counts = {"capInactiveOk": 0, "capInactiveWeak": 0,
                      "capInactiveFail": 0, "capActiveTexels": 0,
                      "capUnique": 0, "capUniqueWeak": 0,
                      "capAmbiguous": 0, "capUnresolved": 0,
                      "bestInvalid": 0, "texelNoBlend": 0,
                      "samplecountMismatchInactive": 0,
                      "samplecountMismatchActive": 0,
                      "lumBorderlineViews": 0, "fitResidualMaxOk": 0.0}
        coverage = {"matchedTexels": len(matched_texels),
                    "panelCoveredTexels": int(np.count_nonzero(covered & (comp_tex == 0))),
                    "replValid": 0, "prodValid": 0, "prodGutter": 0,
                    "prodSourceEqBest": 0, "prodSourceCompared": 0,
                    "candCountHist": {}, "samplecountHist": {},
                    "texelsWithAltAccept": 0, "texelsWithAltAllValid": 0,
                    "texelsWithMandAnchor": 0}
        l0chosen_maxdiff = 0.0
        l0chosen_checked = 0

        # Texel populations for weighted aggregates.
        def texel_flags(t):
            idxs = texel_to_cands[t]
            has_trim_mand = any(bool(cands_v["keep"][i]) and
                                int(cands_v["cat"][i]) in MAND_CODES for i in idxs)
            has_untrim_mand = any(int(cands_v["cat"][i]) in MAND_CODES for i in idxs)
            has_alt_accept = any(int(cands_v["cat"][i]) == 1 for i in idxs)
            has_alt_allvalid = any(int(cands_v["cat"][i]) in (1, 6, 7) for i in idxs)
            return has_trim_mand, has_untrim_mand, has_alt_accept, has_alt_allvalid

        det_texels = {}  # t -> dict(A, wn, weak, unique)
        amb_texels = {}  # t -> list of (A, wn)
        unres_texels = set()

        for t in matched_texels:
            idxs = texel_to_cands[t]
            cvs = [vi for vi in range(nviews) if valid_b[vi, t]]
            coverage["candCountHist"][str(len(cvs))] = \
                coverage["candCountHist"].get(str(len(cvs)), 0) + 1
            coverage["samplecountHist"][str(int(samplecount[t]))] = \
                coverage["samplecountHist"].get(str(int(samplecount[t])), 0) + 1
            if repl_valid[t]:
                coverage["replValid"] += 1
            if prod_valid[t]:
                coverage["prodValid"] += 1
            if prod_gutter[t]:
                coverage["prodGutter"] += 1
            has_trim_mand, has_untrim_mand, has_alt_accept, has_alt_allvalid = \
                texel_flags(t)
            if has_alt_accept:
                coverage["texelsWithAltAccept"] += 1
            if has_alt_allvalid:
                coverage["texelsWithAltAllValid"] += 1

            stage_default = None
            if not cvs:
                stage_default = "notProductionCandidate"
            elif not repl_valid[t]:
                stage_default = "texelNoBlend"
                fit_counts["texelNoBlend"] += 1
            best = int(bestview[t]) if cvs else -1
            if stage_default is None and best not in cvs:
                stage_default = "bestInvalid"
                fit_counts["bestInvalid"] += 1
            if any(int(cands_v["view"][i]) == best
                   and int(cands_v["cat"][i]) in MAND_CODES for i in idxs):
                coverage["texelsWithMandAnchor"] += 1
            if prod_valid[t] and cvs and best in cvs:
                coverage["prodSourceCompared"] += 1
                if int(prod_source[t]) == best:
                    coverage["prodSourceEqBest"] += 1

            if stage_default is not None:
                for i in idxs:
                    stages[i] = stage_default
                if stage_default in ("bestInvalid", "texelNoBlend",
                                     "notProductionCandidate"):
                    unres_texels.add(t)
                continue

            lums = {vi: float(lum_all[vi, t]) for vi in cvs}
            for vi in cvs:
                if vi != best and abs(abs(lums[vi] - lums[best])
                                      - COLOUR_TOLERANCE) <= LUM_BORDERLINE:
                    fit_counts["lumBorderlineViews"] += 1
            passers = passer_views(cvs, lums, best)
            cap_active = len(passers) > MAX_VIEWS
            expected_sc = MAX_VIEWS if cap_active else len(passers)
            if int(samplecount[t]) != expected_sc:
                if cap_active:
                    fit_counts["samplecountMismatchActive"] += 1
                else:
                    fit_counts["samplecountMismatchInactive"] += 1

            fits = []  # (A, wn_clipped, weak, residual)
            if not cap_active:
                fit = fit_weights([chosen[vi, t] for vi in passers], repl[t])
                if fit_passes(fit):
                    wn = clip_renormalise(fit["wn"])
                    fits.append((list(passers), wn, fit["weak"],
                                 fit["residual"]))
                    fit_counts["capInactiveWeak" if fit["weak"]
                               else "capInactiveOk"] += 1
                    fit_counts["fitResidualMaxOk"] = max(
                        fit_counts["fitResidualMaxOk"], fit["residual"])
                else:
                    fit_counts["capInactiveFail"] += 1
            else:
                fit_counts["capActiveTexels"] += 1
                for combo in itertools.combinations(passers[1:], MAX_VIEWS - 1):
                    a_set = [best] + list(combo)
                    fit = fit_weights([chosen[vi, t] for vi in a_set], repl[t])
                    if fit_passes(fit):
                        fits.append((a_set, clip_renormalise(fit["wn"]),
                                     fit["weak"], fit["residual"]))
                if len(fits) == 1:
                    fit_counts["capUniqueWeak" if fits[0][2] else "capUnique"] += 1
                    fit_counts["fitResidualMaxOk"] = max(
                        fit_counts["fitResidualMaxOk"], fits[0][3])
                elif len(fits) > 1:
                    fit_counts["capAmbiguous"] += 1
                else:
                    fit_counts["capUnresolved"] += 1

            cand_view_set = {int(cands_v["view"][i]): i for i in idxs}
            if not cap_active:
                det_texels[t] = (fits[0] if fits else None)
                for i in idxs:
                    vi = int(cands_v["view"][i])
                    if vi not in cvs:
                        stages[i] = "notProductionCandidate"
                    elif vi == best:
                        stages[i] = "anchor"
                    elif vi in passers:
                        stages[i] = "contributor"
                    else:
                        stages[i] = "disagreementRejected"
                if not fits:
                    unres_texels.add(t)
            elif len(fits) == 1:
                a_set, wn, weak, _res = fits[0]
                det_texels[t] = fits[0]
                for i in idxs:
                    vi = int(cands_v["view"][i])
                    if vi not in cvs:
                        stages[i] = "notProductionCandidate"
                    elif vi == best:
                        stages[i] = "anchor"
                    elif vi in a_set:
                        stages[i] = "contributorFitUnique"
                    elif vi in passers:
                        stages[i] = "capDroppedFitUnique"
                    else:
                        stages[i] = "disagreementRejected"
            elif len(fits) > 1:
                amb_texels[t] = [(a_set, wn) for (a_set, wn, _w, _r) in fits]
                sets = [set(a) for (a, _wn, _w, _r) in fits]
                in_all = set.intersection(*sets) if sets else set()
                in_any = set.union(*sets) if sets else set()
                for i in idxs:
                    vi = int(cands_v["view"][i])
                    if vi not in cvs:
                        stages[i] = "notProductionCandidate"
                    elif vi == best:
                        stages[i] = "anchor"
                    elif vi in in_all:
                        stages[i] = "contributorFitUnique"
                        cand_inall[i] = True
                        cand_inany[i] = True
                    elif vi in in_any:
                        stages[i] = "capAmbiguous"
                        cand_inany[i] = True
                    elif vi in passers:
                        # passer in no passing fit: dropped in every fit
                        stages[i] = "capDroppedAllFits"
                    else:
                        stages[i] = "disagreementRejected"
            else:
                unres_texels.add(t)
                for i in idxs:
                    vi = int(cands_v["view"][i])
                    if vi not in cvs:
                        stages[i] = "notProductionCandidate"
                    elif vi == best:
                        stages[i] = "anchor"
                    elif vi in passers:
                        stages[i] = "capUnresolved"
                    else:
                        stages[i] = "disagreementRejected"

        # L0 chosen == L0 bilinear check over matched-texel L0 candidates.
        for t in matched_texels:
            for vi in range(nviews):
                if valid_b[vi, t] and int(level_b[vi, t]) == 0:
                    d = float(np.max(np.abs(chosen[vi, t] - l0bil_b[vi, t])))
                    l0chosen_maxdiff = max(l0chosen_maxdiff, d)
                    l0chosen_checked += 1

        # Candidate stage/support tables.
        coarse = {"anchor": "anchor",
                  "contributor": "contributor",
                  "contributorFitUnique": "contributor",
                  "disagreementRejected": "discardedDisagreement",
                  "capDroppedFitUnique": "discardedCap",
                  "capDroppedAllFits": "discardedCap",
                  "capAmbiguous": "capAmbiguous",
                  "capUnresolved": "capUnresolved",
                  "notProductionCandidate": "other",
                  "texelNoBlend": "other", "bestInvalid": "other"}
        det_set = set(det_texels.keys()) - {t for t, x in det_texels.items()
                                            if x is None}
        for ci in range(cands_v["texel"].size):
            st = stages[ci]
            cat = int(cands_v["cat"][ci])
            eb = float(cands_v["eb"][ci])
            grp = "mandatory" if cat in MAND_CODES else \
                ("accepted" if cat == 1 else ("barrier" if cat == 6 else "other"))
            for pop, sel in (("trimmed", bool(cands_v["keep"][ci])),
                             ("untrimmed", True)):
                if not sel:
                    continue
                add_mass(var_stage_all[pop], (grp, st), 1, eb)
                add_mass(pooled_stage_allcats[pop], (grp, st), 1, eb)
                if grp == "mandatory":
                    add_mass(var_stage[pop], (st,), 1, eb)
                    add_mass(pooled_stage[pop], (st,), 1, eb)
            if cat not in MAND_CODES:
                continue
            for pop, sel in (("trimmed", bool(cands_v["keep"][ci])),
                             ("untrimmed", True)):
                if not sel:
                    continue
                agg["mandatoryMassTrimmed" if pop == "trimmed"
                    else "mandatoryMassUntrimmed"] += eb
                if pop == "trimmed" and st in ("disagreementRejected",
                                                "capDroppedFitUnique",
                                                "capDroppedAllFits"):
                    agg["discardedMassTrimmed"] += eb
                if pop == "trimmed" and st == "anchor":
                    agg["anchorMassTrimmed"] += eb
                t = int(cands_v["texel"][ci])
                if t in det_set:
                    agg["detCoverageMassTrimmed" if pop == "trimmed"
                        else "detCoverageMassUntrimmed"] += eb

        # Bilinear-support classification for mandatory candidates.
        support_counts = {"unclassifiable": 0, "anchorCompMismatch": 0}
        for ci in range(cands_v["texel"].size):
            cat = int(cands_v["cat"][ci])
            if cat not in MAND_CODES:
                continue
            t = int(cands_v["texel"][ci])
            vi = int(cands_v["view"][ci])
            eb = float(cands_v["eb"][ci])
            st = stages[ci]
            ord_t = int(ordinal[t])
            cls = None
            if ord_t < 0 or not bool(diag_valid[vi, ord_t]):
                support_counts["unclassifiable"] += 1
            else:
                anchor_tri = int(diag_anchor[ord_t])
                anchor_comp = int(tri_comp[anchor_tri]) if anchor_tri < ntri else -1
                if anchor_comp != 0:
                    support_counts["anchorCompMismatch"] += 1
                if anchor_comp < 0:
                    support_counts["unclassifiable"] += 1
                else:
                    wins = diag_win[vi, ord_t]
                    comps = []
                    for w in wins:
                        w = int(w)
                        if w >= ntri:
                            comps.append(-1)
                        else:
                            c = int(tri_comp[w])
                            comps.append(c if c >= 0 else -2)
                    u, vv = diag_uv[vi, ord_t]
                    camw, camh = cam_dims[vi]
                    uc = min(max(float(u), 0.0), camw - 1.0)
                    vc = min(max(float(vv), 0.0), camh - 1.0)
                    fx = uc - np.floor(uc)
                    fy = vc - np.floor(vc)
                    cls = classify_support(comps, anchor_comp, float(fx), float(fy))
            for pop, sel in (("trimmed", bool(cands_v["keep"][ci])),
                             ("untrimmed", True)):
                if not sel:
                    continue
                if cls is None:
                    add_mass(var_support[pop], (f"code{cat}", "unclassifiable"), 1, eb)
                    add_mass(pooled_support[pop], (f"code{cat}", "unclassifiable"), 1, eb)
                    add_mass(var_support_stage[pop],
                             (f"code{cat}", "unclassifiable", coarse.get(st, "other")), 1, eb)
                    add_mass(pooled_support_stage[pop],
                             (f"code{cat}", "unclassifiable", coarse.get(st, "other")), 1, eb)
                else:
                    add_mass(var_support[pop], (f"code{cat}", cls["activeClass"]), 1, eb)
                    add_mass(pooled_support[pop], (f"code{cat}", cls["activeClass"]), 1, eb)
                    add_mass(var_support_stage[pop],
                             (f"code{cat}", cls["activeClass"], coarse.get(st, "other")), 1, eb)
                    add_mass(pooled_support_stage[pop],
                             (f"code{cat}", cls["activeClass"], coarse.get(st, "other")), 1, eb)
                    if pop == "untrimmed":
                        add_mass(pooled_support_any[pop], (f"code{cat}", cls["anyClass"]), 1, eb)
                    else:
                        add_mass(pooled_support_any[pop], (f"code{cat}", cls["anyClass"]), 1, eb)
                    if cat == 4:
                        if cls["activeClass"] == "clean" and cls["outerMissing"]:
                            sub = "cleanActive_outerMissing"
                        elif cls["activeClass"] == "clean" and cls["outerForeign"]:
                            sub = "cleanActive_outerForeignOnly"
                        elif cls["activeClass"] == "clean":
                            sub = "cleanActive_noOuterBad"
                        else:
                            sub = f"{cls['activeClass']}Active"
                        add_mass(var_support[pop], (f"code{cat}", sub), 1, eb)
                        add_mass(pooled_support_sub[pop], (f"code{cat}", sub), 1, eb)

        # Texel-level weighted attribution.
        def texel_attribution(t, a_set, wn):
            truth_t = analytic[t]
            vec_m = np.zeros(3)
            vec_o = np.zeros(3)
            wmand = 0.0
            mand_gross = 0.0
            has_mand_acc = False
            eb_by_view = {}
            for i in texel_to_cands[t]:
                eb_by_view[int(cands_v["view"][i])] = float(cands_v["eb"][i])
            for wgt, vi in zip(wn, a_set):
                r = chosen[vi, t] - truth_t
                is_mand = int(level_b[vi, t]) == 0 and int(fpcat_b[vi, t]) in MAND_CODES
                if is_mand:
                    has_mand_acc = True
                    vec_m += wgt * r
                    mand_gross += wgt * float(np.mean(r ** 2))
                    wmand += wgt * eb_by_view.get(vi, float(np.mean(r ** 2)))
                else:
                    vec_o += wgt * r
            resid_r = repl[t] - truth_t
            out = {
                "net": float(np.mean(resid_r ** 2)),
                "M2": float(np.mean(vec_m ** 2)),
                "O2": float(np.mean(vec_o ** 2)),
                "X": float(np.mean(vec_m * vec_o)),
                "gross": float(sum(w * float(np.mean((chosen[vi, t] - truth_t) ** 2))
                                   for w, vi in zip(wn, a_set))),
                "WMAND": float(wmand), "mandGross": float(mand_gross),
                "hasMandAcc": has_mand_acc, "vecM": vec_m,
            }
            return out

        def accumulate(bucket, att, has_alt_accept):
            bucket["texels"] += 1
            for k in ("net", "M2", "O2", "X", "gross", "WMAND", "mandGross"):
                bucket[k] += att[k]
            if att["hasMandAcc"]:
                bucket["mandAcceptedTexels"] += 1
                if has_alt_accept:
                    bucket["avoidableWMAND"] += att["WMAND"]
                    bucket["altAcceptTexels"] += 1

        for t in matched_texels:
            has_trim_mand, has_untrim_mand, has_alt_accept, _ = texel_flags(t)
            if repl_valid[t]:
                mse_repl = float(np.mean((repl[t] - analytic[t]) ** 2))
                if has_trim_mand:
                    net_all["trim"] += mse_repl
                    net_all["trimTexels"] += 1
                if has_untrim_mand:
                    net_all["untrim"] += mse_repl
                    net_all["untrimTexels"] += 1
            if t in det_texels and det_texels[t] is not None:
                a_set, wn, weak, _res = det_texels[t]
                att = texel_attribution(t, a_set, wn)
                if has_trim_mand:
                    accumulate(buckets["detTrim"], att, has_alt_accept)
                    if not weak:
                        accumulate(buckets["strongTrim"], att, has_alt_accept)
                if has_untrim_mand:
                    accumulate(buckets["detUntrim"], att, has_alt_accept)
                    if not weak:
                        accumulate(buckets["strongUntrim"], att, has_alt_accept)
            elif t in amb_texels:
                atts = [texel_attribution(t, a_set, wn)
                        for (a_set, wn) in amb_texels[t]]
                for pop, flag in (("trim", has_trim_mand), ("untrim", has_untrim_mand)):
                    if not flag:
                        continue
                    amb_bounds[pop]["texels"] += 1
                    for k in ("WMAND", "M2"):
                        vals = [a[k] for a in atts]
                        amb_bounds[pop][k][0] += min(vals)
                        amb_bounds[pop][k][1] += max(vals)
            elif t in unres_texels:
                unresolved_counts["texels"] += 1
                # Trivial WMAND bound: max eb over mandatory passer views.
                bound = 0.0
                eb_by_view = {int(cands_v["view"][i]): float(cands_v["eb"][i])
                              for i in texel_to_cands[t]
                              if int(cands_v["cat"][i]) in MAND_CODES}
                if eb_by_view:
                    bound = max(eb_by_view.values())
                for i in texel_to_cands[t]:
                    if int(cands_v["cat"][i]) in MAND_CODES:
                        eb = float(cands_v["eb"][i])
                        if bool(cands_v["keep"][i]):
                            unresolved_counts["candMassTrimmed"] += eb
                        unresolved_counts["candMassUntrimmed"] += eb
                if has_trim_mand:
                    unresolved_counts["boundTrim"] += bound
                if has_untrim_mand:
                    unresolved_counts["boundUntrim"] += bound

        # Seam stage over matched texels (repl valid).
        seam = {"gainOk": 0, "gainBad": 0, "gainMin": None, "gainMax": None,
                "gainMedian": None, "mseReplGainOk": 0.0, "mseProdGainOk": 0.0,
                "mseReplAllMatched": 0.0, "mseProdAllMatched": 0.0,
                "matchedReplValid": 0, "M2prodGainOk": 0.0, "M2replGainOk": 0.0}
        mt = np.array([t for t in matched_texels if repl_valid[t]], dtype=np.int64)
        if mt.size:
            gains, gresid = fit_gain(repl[mt], prod[mt])
            seam["matchedReplValid"] = int(mt.size)
            seam["gainMin"] = float(np.min(gains))
            seam["gainMax"] = float(np.max(gains))
            seam["gainMedian"] = float(np.median(gains))
            seam["gainBad"] = int(np.count_nonzero(gresid > GAIN_FIT_TOL))
            seam["gainOk"] = int(mt.size - seam["gainBad"])
            mse_repl_all = np.mean((repl[mt] - analytic[mt]) ** 2, axis=1)
            mse_prod_all = np.mean((prod[mt] - analytic[mt]) ** 2, axis=1)
            seam["mseReplAllMatched"] = float(np.sum(mse_repl_all))
            seam["mseProdAllMatched"] = float(np.sum(mse_prod_all))
            ok_mask = gresid <= GAIN_FIT_TOL
            seam["mseReplGainOk"] = float(np.sum(mse_repl_all[ok_mask]))
            seam["mseProdGainOk"] = float(np.sum(mse_prod_all[ok_mask]))
            gain_by_texel = {int(t): float(gg) for t, gg in zip(mt.tolist(), gains.tolist())}
            resid_by_texel = {int(t): float(rr) for t, rr in zip(mt.tolist(), gresid.tolist())}
            for t in matched_texels:
                if t in det_texels and det_texels[t] is not None \
                        and resid_by_texel.get(t, 1e9) <= GAIN_FIT_TOL:
                    a_set, wn, _weak, _res = det_texels[t]
                    att = texel_attribution(t, a_set, wn)
                    gg = gain_by_texel[t]
                    seam["M2replGainOk"] += att["M2"]
                    seam["M2prodGainOk"] += float(np.mean((gg * att["vecM"]) ** 2))
        else:
            gain_by_texel, resid_by_texel = {}, {}

        # PNG stage.
        png_info = {"status": "unidentifiable", "reason": None}
        glb_path = DEV_ROOT / "results" / "run-bil" / v / f"w84_{v}_sine_point_prod.glb"
        try:
            png8 = decode_glb_png(glb_path)
            pred8 = srgb8_forward(prod).reshape(height, width, 3)
            valid_mask = (prod_valid & ~prod_gutter).reshape(height, width)
            if png8.shape[:2] != (height, width):
                png_info["reason"] = f"png shape {png8.shape} != atlas {(height, width)}"
            else:
                direct = float(np.mean(png8[valid_mask] == pred8[valid_mask])) \
                    if np.any(valid_mask) else 0.0
                flipped = float(np.mean(png8[::-1][valid_mask] == pred8[valid_mask])) \
                    if np.any(valid_mask) else 0.0
                png_info["exactDirect"] = direct
                png_info["exactFlipped"] = flipped
                if max(direct, flipped) >= PNG_EXACT_MIN:
                    flip = flipped > direct
                    oriented = png8[::-1].copy() if flip else png8
                    png_lin = srgb_inverse8(oriented).reshape(ntex, 3)
                    det_mt = [t for t in matched_texels
                              if t in det_texels and det_texels[t] is not None]
                    png_mse_det = 0.0
                    prod_mse_det = 0.0
                    clamped = 0
                    for t in det_mt:
                        png_mse_det += float(np.mean((png_lin[t] - analytic[t]) ** 2))
                        prod_mse_det += float(np.mean((prod[t] - analytic[t]) ** 2))
                        clamped += int(np.count_nonzero((prod[t] < 0) | (prod[t] > 1)))
                    png_info.update({
                        "status": "ok", "flipped": bool(flip),
                        "pngShape": [int(png8.shape[0]), int(png8.shape[1])],
                        "detTexels": len(det_mt),
                        "pngMseDet": png_mse_det, "prodMseDetSameTexels": prod_mse_det,
                        "clampedChannelsDet": clamped,
                    })
                else:
                    png_info["reason"] = "orientation exact-match below 0.999"
        except Exception as exc:  # reported, not fatal (frozen rule)
            png_info["reason"] = f"{type(exc).__name__}: {exc}"

        probe_entry = probe_by_var.get(v, {})
        rep_stats = dig(probe_entry, "patterns", "sine", "sources", "point",
                        "replication") or {}
        glb_stats = dig(probe_entry, "patterns", "sine", "sources", "point",
                        "prodGlb") or {}

        per_variant[v] = {
            "atlas": [width, height], "nviews": nviews,
            "candidates": int(cands_v["texel"].size),
            "retainedTrimmed": int(np.count_nonzero(cands_v["keep"])),
            "crossRunMismatches": cross,
            "stageMandatory": var_stage, "stageAllGroups": var_stage_all,
            "support": var_support, "supportAnyPooledNote": "see pooled",
            "supportStage": var_support_stage,
            "supportCounts": support_counts,
            "fitCounts": {k: (float(x) if isinstance(x, float) else int(x))
                          for k, x in fit_counts.items()},
            "coverage": coverage,
            "l0ChosenVsL0BilMaxDiff": l0chosen_maxdiff,
            "l0ChosenChecked": l0chosen_checked,
            "seam": seam, "png": png_info,
            "storedReplication": {
                "blendValidDiffTexels": rep_stats.get("blendValidDiffTexels"),
                "blendMaxAbsDiff": rep_stats.get("blendMaxAbsDiff"),
                "singleViewMaxAbsDiff": rep_stats.get("singleViewMaxAbsDiff"),
                "candidates": rep_stats.get("candidates"),
                "disagreements": rep_stats.get("disagreements"),
                "prodGlbTextureWidth": glb_stats.get("textureWidth"),
                "prodGlbTextureHeight": glb_stats.get("textureHeight"),
            },
        }
        vol = time.perf_counter() - tv0
        timings["phaseB_seconds_total"] += vol
        slowest_variant = max(slowest_variant, vol)
        print(f"variant {v}: cands={cands_v['texel'].size} "
              f"detTexels={len(det_set)} amb={len(amb_texels)} "
              f"unres={len(unres_texels)} png={png_info['status']} {vol:.2f}s")

    # ---- Decision components (frozen rule). ----
    trim_mass = agg["mandatoryMassTrimmed"]
    d1 = ratio(agg["discardedMassTrimmed"], trim_mass)
    d2 = ratio(agg["anchorMassTrimmed"], trim_mass)
    det_trim = buckets["detTrim"]
    det_untrim = buckets["detUntrim"]
    d4 = ratio(det_trim["M2"], det_trim["net"])
    d5 = ratio(det_untrim["avoidableWMAND"], det_untrim["WMAND"]) \
        if det_untrim["WMAND"] > 0 else 0.0
    d6_trim = ratio(agg["detCoverageMassTrimmed"], trim_mass)
    d6_untrim = ratio(agg["detCoverageMassUntrimmed"],
                      agg["mandatoryMassUntrimmed"])
    d6 = min(d6_trim, d6_untrim)
    if d6 < 0.90:
        decision = "RECORDS_INSUFFICIENT"
    elif d5 >= 0.50 and d4 >= 0.10:
        decision = "SELECTION_WORTH_PURSUING"
    elif d1 >= 0.50 and d4 < 0.10:
        decision = "MOSTLY_DISCARDED"
    else:
        decision = "MIXED_BOUNDED"

    def bucket_out(b):
        return {
            "texels": b["texels"], "net": b["net"], "M2": b["M2"],
            "O2": b["O2"], "X": b["X"], "gross": b["gross"],
            "WMAND": b["WMAND"], "mandGross": b["mandGross"],
            "avoidableWMAND": b["avoidableWMAND"],
            "mandAcceptedTexels": b["mandAcceptedTexels"],
            "altAcceptTexels": b["altAcceptTexels"],
            "M2shareOfNet": ratio(b["M2"], b["net"]),
            "O2shareOfNet": ratio(b["O2"], b["net"]),
            "crossShareOfNet": ratio(2 * b["X"], b["net"]),
            "cancellationNetOverGross": ratio(b["net"], b["gross"]),
            "WMANDshareOfGross": ratio(b["WMAND"], b["gross"]),
            "mandNetOverMandGross": ratio(b["M2"], b["mandGross"]),
            "avoidableShareOfWMAND": ratio(b["avoidableWMAND"], b["WMAND"])
            if b["WMAND"] > 0 else 0.0,
            "identityCheckNetMinusParts": b["net"] - (b["M2"] + b["O2"] + 2 * b["X"]),
        }

    result = {
        "meta": {
            "devRoot": str(DEV_ROOT),
            "evidenceRoot": str(EVIDENCE_ROOT),
            "config": "dev",
            "freezeCode": freeze.get("code", {}),
            "constants": {
                "colourTolerance": COLOUR_TOLERANCE,
                "maxViewsPerTexel": MAX_VIEWS,
                "fitTol": FIT_TOL, "wnTol": WN_TOL,
                "weakSmin": WEAK_SMIN, "gainFitTol": GAIN_FIT_TOL,
                "pngExactMin": PNG_EXACT_MIN,
            },
            "timingsSeconds": timings,
            "totalSeconds": time.perf_counter() - t_all,
            "slowestVariantSeconds": slowest_variant,
        },
        "trim": {
            "threshold": thr, "candidates": int(eb_pool.size),
            "retained": int(np.count_nonzero(eb_pool <= thr)),
            "expectedThreshold": det["trimThreshold"],
            "expectedCandidates": det["candidates"],
        },
        "pooledStageMandatory": pooled_stage,
        "pooledStageAllGroups": pooled_stage_allcats,
        "pooledSupport": pooled_support,
        "pooledSupportAny": pooled_support_any,
        "pooledSupportSubclass": pooled_support_sub,
        "pooledSupportStage": pooled_support_stage,
        "buckets": {
            "detTrim": bucket_out(det_trim),
            "detUntrim": bucket_out(det_untrim),
            "strongTrim": bucket_out(buckets["strongTrim"]),
            "strongUntrim": bucket_out(buckets["strongUntrim"]),
        },
        "ambiguousBounds": amb_bounds,
        "unresolved": unresolved_counts,
        "netAllReplValidTexels": net_all,
        "mandatoryMass": {
            "trimmed": trim_mass, "untrimmed": agg["mandatoryMassUntrimmed"],
            "discardedTrimmedMass": agg["discardedMassTrimmed"],
            "anchorTrimmedMass": agg["anchorMassTrimmed"],
        },
        "decisionComponents": {
            "D1_discardedShareTrimmed": d1,
            "D2_anchorShareTrimmed": d2,
            "D4_M2shareOfNetDetTrim": d4,
            "D5_avoidableShareWMAND": d5,
            "D6_detCoverageTrimmed": d6_trim,
            "D6_detCoverageUntrimmed": d6_untrim,
            "D6_min": d6,
        },
        "decision": decision,
        "perVariant": per_variant,
    }
    out_path = EVIDENCE_ROOT / "evidence" / "w86_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes((json.dumps(result, indent=1) + "\n").encode("utf-8"))
    print(f"trim thr={thr!r} cands={eb_pool.size} "
          f"retained={int(np.count_nonzero(eb_pool <= thr))}")
    print(f"mandatory trimmed={trim_mass!r} untrimmed={agg['mandatoryMassUntrimmed']!r}")
    print(f"D1={d1!r} D2={d2!r} D4={d4!r} D5={d5!r} D6trim={d6_trim!r} D6untrim={d6_untrim!r}")
    print(f"detTrim={result['buckets']['detTrim']}")
    print(f"detUntrim={result['buckets']['detUntrim']}")
    print(f"DECISION {decision}")
    print(f"wrote {out_path} total={time.perf_counter() - t_all:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
