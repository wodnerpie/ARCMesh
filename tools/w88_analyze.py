#!/usr/bin/env python3
"""W88 Part B analyzer (evaluation only): weighted clean-active-2x2
alternative availability on retained W87 DEV2 evidence.

Frozen spec: Docs/07_validation/w88_preregistration.md. Inputs only
from D:/ARCMesh/W87-dev2-20261212, hash-bound in FREEZE.json (written
by tools/w88_freeze.py) before any result computation; any mismatch,
non-dev root, or existing output refuses to run. Native stored
weights/stages are used as-is (no inference); analytic sine truth
scores stored samples after selection only. No bake/sweep/tuning.

Exit: 0 = sufficient records and conservation holds, 2 = refused or
RECORDS_INSUFFICIENT receipt written.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w84_evaluate as E84  # noqa: E402  (field_rgb, variant order; reused by reference)
from w88_verdict import (  # noqa: E402
    StrictJsonError, FinalizationError, load_strict_json, sha256_file,
    strict_loads, write_strict_json_exclusive,
)

REPO = Path(__file__).resolve().parent.parent
DEV_ROOT = Path("D:/ARCMesh/W87-dev2-20261212")
VARIANT_NAMES = list(E84.VARIANT_NAMES)
COMBOS = (("sine", "point"), ("sine", "int"))
ARMS = ("bil", "renorm")
RUN_DIRS = {"bil": "run-bil", "renorm": "run-renorm"}
CODE_FILES = ["tools/w88_analyze.py", "tools/w88_verdict.py", "tools/w88_test.py",
              "tools/w88_freeze.py", "Docs/07_validation/w88_preregistration.md",
              "tools/w84_evaluate.py", "tools/w81_evaluate.py", "tools/w82_evaluate.py"]
CLASS_NAMES = ["clean", "missing", "foreign", "mixed", "unknown"]
CLASS_CLEAN, CLASS_MISSING, CLASS_FOREIGN, CLASS_MIXED, CLASS_UNKNOWN = range(5)
ALT_STATES = ["none", "definite_contributing", "definite_unselected_only", "possible_only"]
ALT_NONE, ALT_DEF_CONTRIB, ALT_DEF_UNSELECTED, ALT_POSSIBLE_ONLY = range(4)
STAGE_NAMES = {0: "none", 1: "anchor", 2: "contributor", 3: "disagreement", 4: "capDropped"}
RECON_TOL = 1e-5
WN_SUM_TOL = 1e-4


# ------------------------------------------------------------ pure helpers

def classify_active_from_taps(tap_kinds, weights):
    """Support class from per-tap kinds ('clean'/'missing'/'foreign'/
    'unknown') and bilinear weights. Zero-weight taps are inactive."""
    active = [k for k, w in zip(tap_kinds, weights) if w > 0]
    if not active or "unknown" in active:
        return "unknown"
    if "missing" in active and "foreign" in active:
        return "mixed"
    if "missing" in active:
        return "missing"
    if "foreign" in active:
        return "foreign"
    return "clean"


def alt_state_from_counts(definite_diff, contrib_diff, possible_diff):
    """Alternative-only state codes for one (view, texel) candidate."""
    if contrib_diff > 0:
        return ALT_DEF_CONTRIB
    if definite_diff > 0:
        return ALT_DEF_UNSELECTED
    if possible_diff > 0:
        return ALT_POSSIBLE_ONLY
    return ALT_NONE


def trim_keep(eb, thr):
    return np.asarray(eb) <= float(thr)


def _empty_bucket():
    return {"n": 0, "weightedBilError": 0.0, "weightedRenormError": 0.0,
            "weightedError": 0.0, "unweightedEb": 0.0, "unweightedEr": 0.0,
            "wnSum": 0.0}


def _add_to_bucket(bucket, rec):
    wn, eb, er = float(rec["wn"]), float(rec["eb"]), float(rec["er"])
    bucket["n"] += 1
    bucket["weightedBilError"] += wn * eb
    bucket["weightedRenormError"] += wn * er
    bucket["weightedError"] += wn * (eb if rec.get("_arm") != "renorm" else er)
    bucket["unweightedEb"] += eb
    bucket["unweightedEr"] += er
    bucket["wnSum"] += wn


class PartitionAccumulator:
    """One-pass partition sums for candidate (or texel) records.

    Records carry wn/eb/er and grouping fields. Conservation is by
    construction checked by comparing partition sums to the total.
    """

    GROUPINGS = {
        "byAltState": ("altState",),
        "byStage": ("stageName",),
        "bySupportClass": ("supportClass",),
        "byStrictAltState": ("strictAltState",),
        "byStageAlt": ("stageName", "altState"),
        "byClassAlt": ("supportClass", "altState"),
    }

    def __init__(self, arm="bil", groupings=None):
        self.arm = arm
        self.groupings = groupings or self.GROUPINGS
        self.total = _empty_bucket()
        self.parts = {g: {} for g in self.groupings}

    def add(self, rec):
        rec = dict(rec)
        rec["_arm"] = self.arm
        _add_to_bucket(self.total, rec)
        for gname, fields in self.groupings.items():
            key = "|".join(str(rec.get(f, "?")) for f in fields)
            bucket = self.parts[gname].get(key)
            if bucket is None:
                bucket = self.parts[gname][key] = _empty_bucket()
            _add_to_bucket(bucket, rec)

    def summary(self):
        total = dict(self.total)
        total_weighted = total["weightedError"]
        out = {"total": total}
        for gname in self.groupings:
            entries = {}
            for key in sorted(self.parts[gname]):
                b = dict(self.parts[gname][key])
                b["shareWeightedError"] = (b["weightedError"] / total_weighted
                                           if total_weighted > 0 else None)
                b["shareCount"] = (b["n"] / total["n"] if total["n"] > 0 else None)
                entries[key] = b
            out[gname] = entries
        return out


def partition_conservation_ok(summary):
    """(ok, worst_relative_delta) for every grouping in a summary."""
    total = summary["total"]
    worst = 0.0
    ok = True
    for gname, entries in summary.items():
        if gname == "total":
            continue
        for field in ("n", "weightedBilError", "weightedRenormError",
                      "weightedError", "unweightedEb", "unweightedEr", "wnSum"):
            part = sum(b[field] for b in entries.values())
            denom = max(abs(total[field]), 1e-300)
            rel = abs(part - total[field]) / denom if total[field] != 0 else abs(part)
            worst = max(worst, rel)
            if field == "n":
                if part != total[field]:
                    ok = False
            elif rel > 1e-9 and abs(part - total[field]) > 1e-9:
                ok = False
    return ok, worst


def compute_class_codes(diag_winners, diag_uv, diag_valid, covered_idx, anchors,
                        ntex, bake_dims, ntri, tri_comp):
    """Vectorized W87 active-2x2 component class codes (nviews, ntex).

    diag_winners (nviews, ncov, 16) uint, diag_uv (nviews, ncov, 2),
    diag_valid (nviews, ncov) bool, anchors (ncov,) triangle indices.
    Unknown: texel not covered, diag invalid, anchor invalid, or no
    active tap.
    """
    nviews, ncov = diag_valid.shape
    slots = [5, 6, 9, 10]
    win = diag_winners[:, :, slots]
    camw = np.asarray([d[0] for d in bake_dims], dtype=np.float64).reshape(nviews, 1)
    camh = np.asarray([d[1] for d in bake_dims], dtype=np.float64).reshape(nviews, 1)
    uc = np.clip(diag_uv[:, :, 0].astype(np.float64), 0.0, camw - 1.0)
    vc = np.clip(diag_uv[:, :, 1].astype(np.float64), 0.0, camh - 1.0)
    fx = uc - np.floor(uc)
    fy = vc - np.floor(vc)
    weights = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy),
                        (1 - fx) * fy, fx * fy], axis=-1)
    anchor_ok_tri = anchors < ntri
    acom = np.full(anchors.shape, -1, dtype=np.int64)
    if np.any(anchor_ok_tri):
        acom[anchor_ok_tri] = tri_comp[anchors[anchor_ok_tri].astype(np.int64)]
    anchor_ok = anchor_ok_tri & (acom >= 0)
    win_clip = np.clip(win.astype(np.int64), 0, max(ntri - 1, 0))
    win_comp = tri_comp[win_clip] if ntri > 0 else np.full(win.shape, -1, dtype=np.int64)
    is_missing = win >= ntri
    is_foreign = (~is_missing) & (win_comp != acom.reshape(1, ncov, 1))
    active = weights > 0
    has_missing = np.any(active & is_missing, axis=-1)
    has_foreign = np.any(active & is_foreign, axis=-1)
    has_active = np.any(active, axis=-1)
    known = diag_valid & anchor_ok.reshape(1, ncov) & has_active
    codes = np.full((nviews, ncov), CLASS_UNKNOWN, dtype=np.int64)
    codes[known] = CLASS_CLEAN
    codes[known & has_foreign & ~has_missing] = CLASS_FOREIGN
    codes[known & has_missing & ~has_foreign] = CLASS_MISSING
    codes[known & has_missing & has_foreign] = CLASS_MIXED
    full = np.full((nviews, ntex), CLASS_UNKNOWN, dtype=np.int64)
    if ncov:
        full[:, np.asarray(covered_idx, dtype=np.int64)] = codes
    return full


def _alt_state_array(definite, possible, contributing):
    """Per-candidate alternative state codes for boolean (nviews, ntex) masks."""
    def_diff = definite.sum(axis=0, keepdims=True).astype(np.int64) - definite.astype(np.int64)
    contrib_mask = definite & contributing
    contrib_diff = (contrib_mask.sum(axis=0, keepdims=True).astype(np.int64)
                    - contrib_mask.astype(np.int64))
    poss_diff = possible.sum(axis=0, keepdims=True).astype(np.int64) - possible.astype(np.int64)
    state = np.zeros(definite.shape, dtype=np.int64)
    state[(def_diff == 0) & (poss_diff > 0)] = ALT_POSSIBLE_ONLY
    state[(def_diff > 0) & (contrib_diff == 0)] = ALT_DEF_UNSELECTED
    state[contrib_diff > 0] = ALT_DEF_CONTRIB
    return state, def_diff > 0, poss_diff > 0


def compute_alt_fields(valid_l0, rcat, fpcat, class_code, accepted, wn):
    """Different-view alternative availability arrays (nviews, ntex)."""
    depth_clean = valid_l0 & (rcat == 2)
    comp_clean = valid_l0 & (class_code == CLASS_CLEAN)
    primary = depth_clean & comp_clean
    possible = depth_clean & ((class_code == CLASS_CLEAN) | (class_code == CLASS_UNKNOWN))
    union = valid_l0 & (depth_clean | comp_clean)
    strict = valid_l0 & (fpcat == 1)
    contributing = accepted & (wn > 0)
    primary_state, primary_def, primary_poss = _alt_state_array(primary, possible, contributing)
    strict_state, strict_def, _ = _alt_state_array(strict, strict, contributing)
    _, _, depth_poss = _alt_state_array(depth_clean, depth_clean, contributing)
    _, depth_def, _ = _alt_state_array(depth_clean, depth_clean, contributing)
    _, comp_def, _ = _alt_state_array(comp_clean, comp_clean, contributing)
    _, union_def, _ = _alt_state_array(union, union, contributing)
    return {"primaryState": primary_state, "strictState": strict_state,
            "hasAltPrimary": primary_def, "hasAltPrimaryPossible": primary_poss,
            "hasAltStrict": strict_def, "hasAltDepthClean": depth_def,
            "hasAltCompClean": comp_def, "hasAltUnionClean": union_def}


# ------------------------------------------------------------ input plumbing

def _combo_files(tdir, combo):
    pat, src = combo
    p = f"{pat}_{src}"
    names = ["viewvalid.u8", "viewlevel.u8", "viewfpcat.u8", "viewrenormcat.u8",
             "viewaccepted.u8", "viewnormweight.f32", "viewl0bil.f32",
             "viewl0renorm.f32", "viewchosen.f32", "replblend.f32",
             "replblend_valid.u8", "bestview.i32", "samplecount.u8"]
    return {n.split(".")[0]: tdir / f"{p}_{n}" for n in names}


def dev2_input_files(dev_root):
    """Deterministic DEV2 input list (frozen in the preregistration)."""
    dev_root = Path(dev_root)
    files = [dev_root / "results" / "summary.json"]
    for v in VARIANT_NAMES:
        files.append(dev_root / "geometry" / v / "geometry.json")
        for arm in ARMS:
            tdir = dev_root / "results" / RUN_DIRS[arm] / v / "texbin"
            for name in ("texel_component.i8", "texel_world.f64", "texel_covered.u8",
                         "diag_anchor.u32", "diag_covered_index.u32", "diag_uv.f32",
                         "diag_valid.u8", "diag_winners.u32"):
                files.append(tdir / name)
            for combo in COMBOS:
                files.extend(_combo_files(tdir, combo).values())
    return files


def code_input_files():
    return [REPO / rel for rel in CODE_FILES]


def read_bin_exact(path, dtype, shape):
    raw = Path(path).read_bytes()
    arr = np.frombuffer(raw, dtype=dtype)
    expected = int(np.prod(shape)) if shape else 0
    if arr.size != expected:
        raise ValueError(f"{path}: expected {expected} {dtype} values, got {arr.size}")
    return arr.reshape(shape).copy()


def tri_component_map(geom):
    tris = np.array(geom["mesh"]["triangleIndices"], dtype=np.int64)
    tc = np.full(len(tris), -1, dtype=np.int64)
    for ci, comp in enumerate(geom["mesh"]["components"]):
        tc[comp["triFirst"]:comp["triFirst"] + comp["triCount"]] = ci
    return tc, len(tris)


def _ratio(num, den):
    return float(num / den) if den > 0 else None


def _records_from_mask(mask, arrays, meta):
    """Yield record dicts for selected (view, texel) candidates."""
    nviews, ntex = mask.shape
    for flat in np.nonzero(mask.ravel())[0]:
        vi, tex = divmod(int(flat), ntex)
        stage = int(arrays["accepted"][vi, tex])
        yield {
            "variant": meta["variant"], "view": vi, "texel": tex,
            "stageName": STAGE_NAMES.get(stage, f"stage{stage}"),
            "wn": float(arrays["wn"][vi, tex]),
            "eb": float(arrays["eb"][vi, tex]),
            "er": float(arrays["er"][vi, tex]),
            "supportClass": CLASS_NAMES[int(arrays["class_code"][vi, tex])],
            "altState": ALT_STATES[int(arrays["primaryState"][vi, tex])],
            "strictAltState": ALT_STATES[int(arrays["strictState"][vi, tex])],
            "hasAltPrimary": bool(arrays["hasAltPrimary"][vi, tex]),
            "hasAltPrimaryPossible": bool(arrays["hasAltPrimaryPossible"][vi, tex]),
            "hasAltStrict": bool(arrays["hasAltStrict"][vi, tex]),
            "hasAltDepthClean": bool(arrays["hasAltDepthClean"][vi, tex]),
            "hasAltCompClean": bool(arrays["hasAltCompClean"][vi, tex]),
            "hasAltUnionClean": bool(arrays["hasAltUnionClean"][vi, tex]),
        }


# --------------------------------------------------------------------- main

def verify_freeze(freeze_path):
    freeze_path = Path(freeze_path)
    if not freeze_path.is_file():
        raise FinalizationError(f"FREEZE.json missing: {freeze_path}")
    freeze = load_strict_json(freeze_path)
    entries = {e["path"]: e["sha256"] for e in freeze["files"]}
    expected = dev2_input_files(DEV_ROOT) + code_input_files()
    expected_paths = {p.resolve().as_posix() if hasattr(p, "resolve") else str(p)
                      for p in expected}
    # Freeze stores absolute posix paths as resolved at freeze time.
    stored = set(entries)
    wanted = {str(Path(p).resolve()).replace("\\", "/") for p in expected}
    if stored != wanted:
        raise FinalizationError(
            f"freeze file set mismatch missing={sorted(wanted - stored)[:3]} "
            f"extra={sorted(stored - wanted)[:3]}")
    bad = []
    for path, digest in entries.items():
        p = Path(path)
        if not p.is_file() or sha256_file(p) != digest:
            bad.append(path)
    if bad:
        raise FinalizationError(f"freeze hash mismatch (first): {bad[:5]}")
    return freeze, sha256_file(freeze_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-root", default=str(DEV_ROOT))
    ap.add_argument("--evidence-root", required=True)
    args = ap.parse_args()
    t_start = time.time()
    dev_root = Path(args.dev_root)
    if dev_root.resolve() != DEV_ROOT.resolve():
        print(f"ABORT non-DEV2 root refused: {dev_root}")
        return 2
    evidence = Path(args.evidence_root)
    out_path = evidence / "evidence" / "w88_results.json"
    if out_path.exists():
        print(f"ABORT output exists (immutable): {out_path}")
        return 2
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "tmp").mkdir(exist_ok=True)
    try:
        freeze, freeze_sha = verify_freeze(evidence / "FREEZE.json")
    except (FinalizationError, StrictJsonError, KeyError) as exc:
        print(f"ABORT freeze verification failed: {exc}")
        return 2

    fatal = []
    sufficiency = {"freezeOk": True, "fatalFailures": fatal}
    # DEV2 summary reference (legacy tolerant parse: it may carry Infinity).
    ref_raw = (dev_root / "results" / "summary.json").read_bytes()
    ref_obj = json.loads(ref_raw.decode("utf-8"))  # stdlib permissive, reference only
    ref_trim = ref_obj.get("pooledTrimmed", {})

    # Per-variant static data.
    variants = {}
    params_ref = None
    params_identical = True
    for v in VARIANT_NAMES:
        geom = json.loads((dev_root / "geometry" / v / "geometry.json").read_text(encoding="utf-8"))
        if params_ref is None:
            params_ref = geom["params"]
        elif geom["params"] != params_ref:
            params_identical = False
        tc, ntri = tri_component_map(geom)
        variants[v] = {"geom": geom, "params": geom["params"], "tri_comp": tc,
                       "ntri": ntri,
                       "nviews": len(geom["bakeCameras"]),
                       "bake_dims": [(c["width"], c["height"]) for c in geom["bakeCameras"]],
                       "ntex": geom["atlas"]["width"] * geom["atlas"]["height"]}
    sufficiency["paramsIdenticalAcrossVariants"] = params_identical
    if not params_identical:
        fatal.append("params differ across variants")

    def load_combo(v, arm, combo):
        st = variants[v]
        tdir = dev_root / "results" / RUN_DIRS[arm] / v / "texbin"
        f = _combo_files(tdir, combo)
        n, nt = st["nviews"], st["ntex"]
        return {
            "valid": read_bin_exact(f["viewvalid"], np.uint8, (n * nt,)).reshape(n, nt) != 0,
            "level": read_bin_exact(f["viewlevel"], np.uint8, (n * nt,)).reshape(n, nt),
            "fpcat": read_bin_exact(f["viewfpcat"], np.uint8, (n * nt,)).reshape(n, nt),
            "rcat": read_bin_exact(f["viewrenormcat"], np.uint8, (n * nt,)).reshape(n, nt),
            "accepted": read_bin_exact(f["viewaccepted"], np.uint8, (n * nt,)).reshape(n, nt),
            "wn": read_bin_exact(f["viewnormweight"], np.float32, (n * nt,)).reshape(n, nt).astype(np.float64),
            "bil": read_bin_exact(f["viewl0bil"], np.float32, (n * nt, 3)).reshape(n, nt, 3).astype(np.float64),
            "ren": read_bin_exact(f["viewl0renorm"], np.float32, (n * nt, 3)).reshape(n, nt, 3).astype(np.float64),
            "chosen": read_bin_exact(f["viewchosen"], np.float32, (n * nt, 3)).reshape(n, nt, 3).astype(np.float64),
            "repl": read_bin_exact(f["replblend"], np.float32, (nt, 3)).astype(np.float64),
            "replvalid": read_bin_exact(f["replblend_valid"], np.uint8, (nt,)) != 0,
            "bestview": read_bin_exact(f["bestview"], np.int32, (nt,)),
            "samplecount": read_bin_exact(f["samplecount"], np.uint8, (nt,)),
        }

    def load_static(v, arm):
        st = variants[v]
        tdir = dev_root / "results" / RUN_DIRS[arm] / v / "texbin"
        nt, n = st["ntex"], st["nviews"]
        comp = read_bin_exact(tdir / "texel_component.i8", np.int8, (nt,)).astype(np.int64)
        world = read_bin_exact(tdir / "texel_world.f64", np.float64, (nt, 3))
        covered = read_bin_exact(tdir / "texel_covered.u8", np.uint8, (nt,)) != 0
        cidx = read_bin_exact(tdir / "diag_covered_index.u32", np.uint32,
                              (int(np.count_nonzero(covered)),)).astype(np.int64)
        ncov = int(np.count_nonzero(covered))
        anchors = read_bin_exact(tdir / "diag_anchor.u32", np.uint32, (ncov,))
        diag_uv = read_bin_exact(tdir / "diag_uv.f32", np.float32, (n * ncov, 2)).reshape(n, ncov, 2)
        diag_win = read_bin_exact(tdir / "diag_winners.u32", np.uint32, (n * ncov * 16,)).reshape(n, ncov, 16)
        diag_valid = read_bin_exact(tdir / "diag_valid.u8", np.uint8, (n * ncov,)).reshape(n, ncov) != 0
        class_code = compute_class_codes(diag_win, diag_uv, diag_valid, cidx, anchors,
                                         nt, st["bake_dims"], st["ntri"], st["tri_comp"])
        diag_raw = {"covered_index": cidx, "anchor": anchors, "uv": diag_uv,
                    "winners": diag_win, "valid": diag_valid}
        return {"comp": comp, "world": world, "covered": covered,
                "class_code": class_code, "diag_raw": diag_raw,
                "covered_index_matches": bool(np.array_equal(cidx, np.nonzero(covered)[0]))}

    # --- trim pass (bil arm, panel, per combo) ---
    t_trim0 = time.time()
    thr = {}
    trim_info = {}
    for combo in COMBOS:
        pat, src = combo
        eb_all = []
        for v in VARIANT_NAMES:
            st = variants[v]
            stat = load_static(v, "bil")
            truth = E84.field_rgb(stat["world"], stat["comp"], pat, st["params"])
            d = load_combo(v, "bil", combo)
            eb = np.mean((d["bil"] - truth[None, :, :]) ** 2, axis=2)
            m = d["valid"] & (d["level"] == 0) & (stat["comp"][None, :] == 0)
            eb_all.append(eb[m])
        eb_pool = np.concatenate(eb_all) if eb_all else np.zeros(0)
        thr[combo] = float(np.quantile(eb_pool, 0.95)) if eb_pool.size else 0.0
        key = f"{pat}_{src}"
        ref = ref_trim.get(key, {})
        match = (ref.get("trimThreshold") == thr[combo]
                 and ref.get("panelL0Candidates") == int(eb_pool.size))
        trim_info[key] = {"threshold": thr[combo], "candidates": int(eb_pool.size),
                          "summaryThreshold": ref.get("trimThreshold"),
                          "summaryCandidates": ref.get("panelL0Candidates"),
                          "match": bool(match)}
        if not match:
            fatal.append(f"trim mismatch {key}")
    trim_seconds = round(time.time() - t_trim0, 3)
    sufficiency["trim"] = trim_info
    sufficiency["trimSeconds"] = trim_seconds
    if fatal:
        receipt = {"schema": "w88_dev2_weighted_alt_v1", "devRoot": str(dev_root),
                   "freezeSha256": freeze_sha, "sufficiency": sufficiency,
                   "descriptiveClass": "RECORDS_INSUFFICIENT",
                   "headlineClaimed": False}
        write_strict_json_exclusive(out_path, receipt)
        print(f"[w88_analyze] INSUFFICIENT trim/freeze stage: {fatal}")
        return 2

    # --- main pass ---
    t_main0 = time.time()
    # accumulators[(arm, combo_key, scope, trim_mode)] and unselected/texel variants
    acc = {}
    acc_unselected = {}
    acc_texel = {}
    texel_groupings = {"byHasAltDefinite": ("altTexelState",), "byTexelStageKind": ("stageKind",)}

    def get_acc(store, key, arm, groupings=None):
        if key not in store:
            store[key] = PartitionAccumulator(arm, groupings)
        return store[key]

    suff = {"crossRunMismatchElements": {}, "coveredIndexMismatchVariants": [],
            "wnNonfinite": 0, "wnNegative": 0, "wnOverOne": 0,
            "wnSumViolationsReplValid": 0, "wnSumViolationsNoBlend": 0,
            "stageWnInconsistent": {"acceptedZeroWn": 0, "unselectedPositiveWn": 0,
                                    "stage0PositiveWn": 0, "stageOther": 0},
            "samplecountMismatchTexels": 0, "anchorBestviewMismatchTexels": 0,
            "reconMaxAbsDiff": 0.0, "reconBadTexels": 0,
            "diagUnknownValidL0Candidates": 0,
            "acceptedPartialClassUnknownWeightedBil": 0.0,
            "partialStageOtherCandidates": 0}
    cross_keys = ["valid", "level", "fpcat", "rcat", "bil", "ren"]

    for v in VARIANT_NAMES:
        st = variants[v]
        stat_by_arm = {arm: load_static(v, arm) for arm in ARMS}
        for arm in ARMS:
            if not stat_by_arm[arm]["covered_index_matches"]:
                suff["coveredIndexMismatchVariants"].append(f"{v}/{arm}")
        # cross-run diag equality (element mismatches)
        for name in ("covered_index", "anchor", "uv", "winners", "valid"):
            a, b = stat_by_arm["bil"]["diag_raw"][name], stat_by_arm["renorm"]["diag_raw"][name]
            mism = int(np.count_nonzero(a != b)) if a.shape == b.shape else -1
            suff["crossRunMismatchElements"][f"{v}/diag_{name}"] = mism
        for arm in ARMS:
            stat = stat_by_arm[arm]
            comp = stat["comp"]
            for combo in COMBOS:
                pat, src = combo
                ckey = f"{pat}_{src}"
                truth = E84.field_rgb(stat["world"], comp, pat, st["params"])
                d = load_combo(v, arm, combo)
                if arm == "bil":
                    other_dir = dev_root / "results" / RUN_DIRS["renorm"] / v / "texbin"
                    of = _combo_files(other_dir, combo)
                    shapes = {"valid": (st["nviews"] * st["ntex"],), "level": (st["nviews"] * st["ntex"],),
                              "fpcat": (st["nviews"] * st["ntex"],), "rcat": (st["nviews"] * st["ntex"],),
                              "bil": (st["nviews"] * st["ntex"], 3), "ren": (st["nviews"] * st["ntex"], 3)}
                    dtypes = {"valid": np.uint8, "level": np.uint8, "fpcat": np.uint8,
                              "rcat": np.uint8, "bil": np.float32, "ren": np.float32}
                    file_keys = {"valid": "viewvalid", "level": "viewlevel",
                                 "fpcat": "viewfpcat", "rcat": "viewrenormcat",
                                 "bil": "viewl0bil", "ren": "viewl0renorm"}
                    for k in cross_keys:
                        other = read_bin_exact(of[file_keys[k]], dtypes[k], shapes[k])
                        mine = {"valid": d["valid"], "level": d["level"], "fpcat": d["fpcat"],
                                "rcat": d["rcat"], "bil": d["bil"], "ren": d["ren"]}[k]
                        suff["crossRunMismatchElements"][f"{v}/{ckey}/{k}"] = int(
                            np.count_nonzero(mine.reshape(-1) != other.reshape(-1)))
                eb = np.mean((d["bil"] - truth[None, :, :]) ** 2, axis=2)
                er = np.mean((d["ren"] - truth[None, :, :]) ** 2, axis=2)
                wn = d["wn"]
                # wn / stage sufficiency (stored records only)
                suff["wnNonfinite"] += int(np.count_nonzero(~np.isfinite(wn)))
                suff["wnNegative"] += int(np.count_nonzero(wn < 0))
                suff["wnOverOne"] += int(np.count_nonzero(wn > 1.0 + 1e-6))
                wn_sum = wn.sum(axis=0)
                rv = d["replvalid"]
                suff["wnSumViolationsReplValid"] += int(
                    np.count_nonzero(np.abs(wn_sum[rv] - 1.0) > WN_SUM_TOL)) if np.any(rv) else 0
                suff["wnSumViolationsNoBlend"] += int(
                    np.count_nonzero(np.abs(wn_sum[~rv]) > WN_SUM_TOL)) if np.any(~rv) else 0
                stage = d["accepted"]
                accepted_mask = (stage == 1) | (stage == 2)
                suff["stageWnInconsistent"]["acceptedZeroWn"] += int(
                    np.count_nonzero(accepted_mask & (wn <= 0)))
                suff["stageWnInconsistent"]["unselectedPositiveWn"] += int(
                    np.count_nonzero(((stage == 3) | (stage == 4)) & (wn > 0)))
                suff["stageWnInconsistent"]["stage0PositiveWn"] += int(
                    np.count_nonzero((stage == 0) & (wn > 0)))
                suff["stageWnInconsistent"]["stageOther"] += int(
                    np.count_nonzero(stage > 4))
                acc_count = accepted_mask.sum(axis=0)
                suff["samplecountMismatchTexels"] += int(
                    np.count_nonzero(acc_count != d["samplecount"].astype(np.int64)))
                anchor_is = stage == 1
                anchor_count = anchor_is.sum(axis=0)
                anchor_view = np.where(anchor_is.any(axis=0),
                                       np.argmax(anchor_is, axis=0), -1)
                bad_anchor = rv & ((anchor_count != 1) | (anchor_view != d["bestview"]))
                suff["anchorBestviewMismatchTexels"] += int(np.count_nonzero(bad_anchor))
                recon = np.sum(wn[:, :, None] * d["chosen"], axis=0)
                if np.any(rv):
                    diff = np.abs(recon[rv] - d["repl"][rv])
                    suff["reconMaxAbsDiff"] = max(suff["reconMaxAbsDiff"], float(diff.max()))
                    suff["reconBadTexels"] += int(np.count_nonzero(diff.max(axis=1) > RECON_TOL))
                valid_l0 = d["valid"] & (d["level"] == 0)
                class_code = stat["class_code"]
                suff["diagUnknownValidL0Candidates"] += int(
                    np.count_nonzero(valid_l0 & (class_code == CLASS_UNKNOWN)))
                alt = compute_alt_fields(valid_l0, d["rcat"], d["fpcat"], class_code,
                                         accepted_mask, wn)
                arrays = {"accepted": stage, "wn": wn, "eb": eb, "er": er,
                          "class_code": class_code, **alt}
                keep = trim_keep(eb, thr[combo])
                meta = {"variant": v}
                scopes = [("panel", comp[None, :] == 0)]
                if combo == ("sine", "point"):
                    scopes.append(("allcomp", comp[None, :] >= 0))
                partial_acc = valid_l0 & (d["rcat"] == 1) & accepted_mask
                suff["acceptedPartialClassUnknownWeightedBil"] += float(
                    np.sum(wn[partial_acc & (class_code == CLASS_UNKNOWN)] *
                           eb[partial_acc & (class_code == CLASS_UNKNOWN)])) if arm == "bil" else 0.0
                suff["partialStageOtherCandidates"] += int(np.count_nonzero(
                    valid_l0 & (d["rcat"] == 1) & (stage == 0)))
                for scope_name, scope_mask in scopes:
                    for trim_mode in ("untrimmed", "trimmed"):
                        tmask = keep if trim_mode == "trimmed" else np.ones_like(keep)
                        key = (arm, ckey, scope_name, trim_mode)
                        acc_ = get_acc(acc, key, arm)
                        for rec in _records_from_mask(partial_acc & scope_mask & tmask, arrays, meta):
                            acc_.add(rec)
                        key_u = (arm, ckey, scope_name, trim_mode)
                        accu = get_acc(acc_unselected, key_u, arm)
                        unselected = valid_l0 & (d["rcat"] == 1) & ((stage == 3) | (stage == 4))
                        for rec in _records_from_mask(unselected & scope_mask & tmask, arrays, meta):
                            accu.add(rec)
                        # texel-level records from trimmed/untrimmed accepted partials
                        cand = partial_acc & scope_mask & tmask
                        has_cand = cand.any(axis=0)
                        if np.any(has_cand):
                            w_eb_tex = np.sum(np.where(cand, wn * eb, 0.0), axis=0)
                            w_er_tex = np.sum(np.where(cand, wn * er, 0.0), axis=0)
                            has_alt_tex = (cand & alt["hasAltPrimary"]).any(axis=0)
                            has_poss_tex = (cand & alt["hasAltPrimaryPossible"]).any(axis=0)
                            has_anchor = (cand & (stage == 1)).any(axis=0)
                            has_contrib = (cand & (stage == 2)).any(axis=0)
                            acct = get_acc(acc_texel, key, arm, texel_groupings)
                            for tex in np.nonzero(has_cand)[0]:
                                if has_alt_tex[tex]:
                                    alt_state = "definite"
                                elif has_poss_tex[tex]:
                                    alt_state = "possible_only"
                                else:
                                    alt_state = "none"
                                kind = ("anchorAndContributor" if has_anchor[tex] and has_contrib[tex]
                                        else "anchorOnly" if has_anchor[tex]
                                        else "contributorOnly" if has_contrib[tex] else "acceptedOther")
                                acct.add({"wn": 1.0, "eb": float(w_eb_tex[tex]),
                                          "er": float(w_er_tex[tex]), "altTexelState": alt_state,
                                          "stageKind": kind,
                                          "stageName": kind, "altState": alt_state,
                                          "supportClass": "texel", "strictAltState": alt_state})
    main_seconds = round(time.time() - t_main0, 3)
    sufficiency.update(suff)
    sufficiency["mainSeconds"] = main_seconds
    sufficiency["trimSeconds"] = trim_seconds
    if suff["wnNonfinite"] > 0:
        fatal.append(f"nonfinite stored wn count {suff['wnNonfinite']}")
    if suff["reconMaxAbsDiff"] > RECON_TOL:
        fatal.append(f"reconstruction max diff {suff['reconMaxAbsDiff']} > {RECON_TOL}")
    if suff["coveredIndexMismatchVariants"]:
        fatal.append(f"covered index mismatch {suff['coveredIndexMismatchVariants']}")
    if suff["wnSumViolationsReplValid"] > 0:
        fatal.append(f"wn sum violations on repl-valid texels {suff['wnSumViolationsReplValid']}")

    # Summaries + conservation.
    tables = {}
    conservation = []
    for store, store_name in ((acc, "acceptedPartial"), (acc_unselected, "unselectedPartial"),
                              (acc_texel, "texelLevel")):
        for key in sorted(store):
            arm, ckey, scope_name, trim_mode = key
            summary = store[key].summary()
            ok, worst = partition_conservation_ok(summary)
            conservation.append({"table": f"{store_name}/{arm}/{ckey}/{scope_name}/{trim_mode}",
                                 "ok": bool(ok), "worstRelativeDelta": float(worst)})
            if not ok:
                fatal.append(f"conservation failed {store_name}/{key}")
            tables.setdefault(f"{arm}/{ckey}/{scope_name}/{trim_mode}", {})[store_name] = summary
    sufficiency["conservationOk"] = all(c["ok"] for c in conservation)
    sufficiency["conservationWorstRelativeDelta"] = (
        max((c["worstRelativeDelta"] for c in conservation), default=0.0))
    sufficiency["fatalFailures"] = fatal

    # Headline (primary slice) shares.
    def _alt_weighted(summary, states):
        return sum(summary["byAltState"][s]["weightedError"]
                   for s in states if s in summary["byAltState"])

    def _slice_headline(arm, ckey, scope_name, trim_mode):
        entry = tables.get(f"{arm}/{ckey}/{scope_name}/{trim_mode}", {})
        summary = entry.get("acceptedPartial")
        if not summary or summary["total"]["weightedError"] <= 0:
            return {"totalWeightedError": 0.0, "definitePrimaryShare": None,
                    "possibleUpperShare": None, "strictShare": None,
                    "deltaCleanMinusStrict": None, "alreadyContributingShareOfDefinite": None}
        total = summary["total"]["weightedError"]
        definite = _alt_weighted(summary, ("definite_contributing", "definite_unselected_only"))
        possible_only = _alt_weighted(summary, ("possible_only",))
        contrib = _alt_weighted(summary, ("definite_contributing",))
        strict_definite = sum(b["weightedError"] for k, b in summary["byStrictAltState"].items()
                              if k in ("definite_contributing", "definite_unselected_only"))
        return {"totalWeightedError": float(total),
                "definitePrimaryWeightedError": float(definite),
                "definitePrimaryShare": _ratio(definite, total),
                "possibleUpperShare": _ratio(definite + possible_only, total),
                "strictShare": _ratio(strict_definite, total),
                "deltaCleanMinusStrict": (float(definite / total - strict_definite / total)
                                          if total > 0 else None),
                "alreadyContributingShareOfDefinite": _ratio(contrib, definite),
                "acceptedPartialCandidates": summary["total"]["n"]}

    headline = {}
    for arm in ARMS:
        headline[f"{arm}/sine_point/panel/trimmed"] = _slice_headline(arm, "sine_point", "panel", "trimmed")
        headline[f"{arm}/sine_point/panel/untrimmed"] = _slice_headline(arm, "sine_point", "panel", "untrimmed")
    primary = headline["bil/sine_point/panel/trimmed"]
    enough = not fatal
    if not enough:
        descriptive = "RECORDS_INSUFFICIENT"
    elif primary["definitePrimaryShare"] is not None and primary["definitePrimaryShare"] >= 0.50:
        descriptive = "CLEAN_ALT_WEIGHTED_MAJORITY"
    else:
        descriptive = "CLEAN_ALT_WEIGHTED_MINORITY"
    ambiguous = bool(primary["definitePrimaryShare"] is not None
                     and primary["possibleUpperShare"] is not None
                     and primary["definitePrimaryShare"] < 0.50 <= primary["possibleUpperShare"])
    # Finite guard: refuse to serialize any non-finite float.
    receipt = {"schema": "w88_dev2_weighted_alt_v1", "devRoot": str(dev_root),
               "freezeSha256": freeze_sha, "freezeFiles": len(freeze["files"]),
               "sufficiency": sufficiency, "conservation": conservation,
               "tables": tables, "headline": headline,
               "primarySlice": "bil/sine_point/panel/trimmed",
               "primary": primary,
               "descriptiveClass": descriptive,
               "altMajorityAmbiguousDueUnknowns": ambiguous,
               "headlineClaimed": bool(enough),
               "elapsedSeconds": {"trim": trim_seconds, "main": main_seconds,
                                  "total": round(time.time() - t_start, 3)}}
    try:
        sha = write_strict_json_exclusive(out_path, receipt)
    except StrictJsonError as exc:
        print(f"ABORT receipt not strict JSON: {exc}")
        return 2
    print(f"[w88_analyze] class={descriptive} primaryShare={primary['definitePrimaryShare']} "
          f"strict={primary['strictShare']} sha256={sha} seconds={receipt['elapsedSeconds']}")
    return 0 if enough else 2


if __name__ == "__main__":
    raise SystemExit(main())
