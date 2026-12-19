#!/usr/bin/env python3
"""W89 analyzer (evaluation only): depth-only suppression counterfactual
on retained W87 DEV2 stored production bilinear records.

Frozen spec: Docs/07_validation/w89_preregistration.md. Bilinear run
only; renorm arm never read; policy decision reads only
valid/level/rcat/stage/wn (tools/w89_policy.py). Truth and diag
component classes score/report after weights are fixed. Hash-bound
inputs in FREEZE.json (tools/w89_freeze.py) verified before any
result; any mismatch, non-DEV2 root, or existing output refuses.

Exit: 0 = sufficient records, 2 = refused or RECORDS_INSUFFICIENT.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w84_evaluate as E84  # noqa: E402  (field_rgb, variant/component order)
from w88_analyze import compute_class_codes, tri_component_map  # noqa: E402
from w88_verdict import (  # noqa: E402
    FinalizationError, StrictJsonError, load_strict_json, sha256_file,
    write_strict_json_exclusive,
)
from w89_policy import (  # noqa: E402
    CLASS_FOREIGN, CLASS_MIXED, RCAT_PARTIAL, STAGE_ANCHOR,
    STAGE_CAP_DROPPED, STAGE_CONTRIBUTOR, STAGE_DISAGREEMENT, STAGE_NONE,
    blend_colors, counterfactual_weights, decide_label,
    evaluation_only_splits, population_summary, texel_errors,
)

REPO = Path(__file__).resolve().parent.parent
DEV_ROOT = Path("D:/ARCMesh/W87-dev2-20261212")
VARIANT_NAMES = list(E84.VARIANT_NAMES)
COMPONENT_NAMES = list(E84.COMPONENT_NAMES)
COMBOS = (("sine", "point"), ("sine", "int"))
CODE_FILES = ["tools/w89_analyze.py", "tools/w89_policy.py",
              "tools/w89_freeze.py", "tools/w89_test.py",
              "tools/w89_finalize.py",
              "Docs/07_validation/w89_preregistration.md",
              "tools/w88_verdict.py", "tools/w88_analyze.py",
              "tools/w84_evaluate.py", "tools/w81_evaluate.py",
              "tools/w82_evaluate.py"]
RECON_TOL = 1e-5
WN_SUM_TOL = 1e-4
REPRO_REL_TOL = 1e-4


def _combo_files(tdir, combo):
    pat, src = combo
    p = f"{pat}_{src}"
    names = ["viewvalid.u8", "viewlevel.u8", "viewfpcat.u8", "viewrenormcat.u8",
             "viewaccepted.u8", "viewnormweight.f32", "viewl0bil.f32",
             "viewchosen.f32", "replblend.f32", "replblend_valid.u8",
             "bestview.i32", "samplecount.u8"]
    return {n.split(".")[0]: tdir / f"{p}_{n}" for n in names}


def dev2_bil_input_files(dev_root):
    """Deterministic DEV2 bilinear-run input list (frozen)."""
    dev_root = Path(dev_root)
    files = [dev_root / "results" / "summary.json"]
    for v in VARIANT_NAMES:
        files.append(dev_root / "geometry" / v / "geometry.json")
        tdir = dev_root / "results" / "run-bil" / v / "texbin"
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


def verify_freeze(freeze_path):
    freeze_path = Path(freeze_path)
    if not freeze_path.is_file():
        raise FinalizationError(f"FREEZE.json missing: {freeze_path}")
    freeze = load_strict_json(freeze_path)
    entries = {e["path"]: e["sha256"] for e in freeze["files"]}
    expected = dev2_bil_input_files(DEV_ROOT) + code_input_files()
    wanted = {str(Path(p).resolve()).replace("\\", "/") for p in expected}
    stored = set(entries)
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


class TexelAccum:
    """Pooled summed texel metrics over masks (ratios at finalize)."""

    def __init__(self):
        self.s = {"texels": 0, "netBase": 0.0, "netCF": 0.0,
                  "maeBase": 0.0, "maeCF": 0.0, "grossBase": 0.0, "grossCF": 0.0}

    def add(self, mask, mse_b, mse_c, mae_b, mae_c, gb_t, gc_t):
        if not np.any(mask):
            return
        self.s["texels"] += int(np.count_nonzero(mask))
        self.s["netBase"] += float(np.sum(mse_b[mask]))
        self.s["netCF"] += float(np.sum(mse_c[mask]))
        self.s["maeBase"] += float(np.sum(mae_b[mask]))
        self.s["maeCF"] += float(np.sum(mae_c[mask]))
        self.s["grossBase"] += float(np.sum(gb_t[mask]))
        self.s["grossCF"] += float(np.sum(gc_t[mask]))

    def summary(self):
        def r(num, den):
            return float(num / den) if den else None
        s = self.s
        return {"texels": s["texels"], "netBase": s["netBase"], "netCF": s["netCF"],
                "netRatio": r(s["netCF"], s["netBase"]),
                "netDelta": s["netCF"] - s["netBase"],
                "maeBase": s["maeBase"], "maeCF": s["maeCF"],
                "maeRatio": r(s["maeCF"], s["maeBase"]),
                "maeDelta": s["maeCF"] - s["maeBase"],
                "grossBase": s["grossBase"], "grossCF": s["grossCF"],
                "grossRatio": r(s["grossCF"], s["grossBase"]),
                "cancelBase": r(s["netBase"], s["grossBase"]),
                "cancelCF": r(s["netCF"], s["grossCF"])}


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
    out_path = evidence / "evidence" / "w89_results.json"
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
    ref_raw = (dev_root / "results" / "summary.json").read_bytes()
    ref_obj = json.loads(ref_raw.decode("utf-8"))  # stdlib permissive, reference only
    ref_trim = ref_obj.get("pooledTrimmed", {})
    ref_blend = ref_obj.get("blendAttribution", {})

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
                       "ntri": ntri, "nviews": len(geom["bakeCameras"]),
                       "bake_dims": [(c["width"], c["height"]) for c in geom["bakeCameras"]],
                       "ntex": geom["atlas"]["width"] * geom["atlas"]["height"]}
    sufficiency["paramsIdenticalAcrossVariants"] = params_identical
    if not params_identical:
        fatal.append("params differ across variants")

    def load_combo_bil(v, combo):
        st = variants[v]
        tdir = dev_root / "results" / "run-bil" / v / "texbin"
        f = _combo_files(tdir, combo)
        n, nt = st["nviews"], st["ntex"]
        return {
            "valid": read_bin_exact(f["viewvalid"], np.uint8, (n * nt,)).reshape(n, nt) != 0,
            "level": read_bin_exact(f["viewlevel"], np.uint8, (n * nt,)).reshape(n, nt),
            "rcat": read_bin_exact(f["viewrenormcat"], np.uint8, (n * nt,)).reshape(n, nt),
            "stage": read_bin_exact(f["viewaccepted"], np.uint8, (n * nt,)).reshape(n, nt),
            "wn": read_bin_exact(f["viewnormweight"], np.float32, (n * nt,)).reshape(n, nt).astype(np.float64),
            "bil": read_bin_exact(f["viewl0bil"], np.float32, (n * nt, 3)).reshape(n, nt, 3).astype(np.float64),
            "chosen": read_bin_exact(f["viewchosen"], np.float32, (n * nt, 3)).reshape(n, nt, 3).astype(np.float64),
            "repl": read_bin_exact(f["replblend"], np.float32, (nt, 3)).astype(np.float64),
            "replvalid": read_bin_exact(f["replblend_valid"], np.uint8, (nt,)) != 0,
            "bestview": read_bin_exact(f["bestview"], np.int32, (nt,)),
            "samplecount": read_bin_exact(f["samplecount"], np.uint8, (nt,)),
        }

    def load_static_bil(v):
        st = variants[v]
        tdir = dev_root / "results" / "run-bil" / v / "texbin"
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
        return {"comp": comp, "world": world, "covered": covered,
                "class_code": class_code,
                "covered_index_matches": bool(np.array_equal(cidx, np.nonzero(covered)[0]))}

    # --- trim pass (bil, panel, per combo; exact-match requirement) ---
    t_trim0 = time.time()
    thr = {}
    trim_info = {}
    static_cache = {}
    for v in VARIANT_NAMES:
        static_cache[v] = load_static_bil(v)
    for combo in COMBOS:
        pat, src = combo
        eb_all = []
        for v in VARIANT_NAMES:
            st = variants[v]
            stat = static_cache[v]
            truth = E84.field_rgb(stat["world"], stat["comp"], pat, st["params"])
            d = load_combo_bil(v, combo)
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
        receipt = {"schema": "w89_dev2_counterfactual_v1", "devRoot": str(dev_root),
                   "freezeSha256": freeze_sha, "sufficiency": sufficiency,
                   "decision": "RECORDS_INSUFFICIENT", "headlineClaimed": False}
        write_strict_json_exclusive(out_path, receipt)
        print(f"[w89_analyze] INSUFFICIENT trim/freeze stage: {fatal}")
        return 2

    # --- main pass ---
    t_main0 = time.time()
    suff = {"wnNonfinite": 0, "wnNegative": 0, "wnOverOne": 0,
            "wnSumViolationsReplValid": 0, "wnSumViolationsNoBlend": 0,
            "stageWnInconsistent": {"acceptedZeroWn": 0, "unselectedPositiveWn": 0,
                                    "stage0PositiveWn": 0, "stageOther": 0},
            "samplecountMismatchTexels": 0, "anchorBestviewMismatchTexels": 0,
            "coveredIndexMismatchVariants": [],
            "reconMaxAbsDiff": 0.0, "reconBadTexels": 0,
            "unchangedTexelViolations": 0, "cfNonfiniteTexels": 0,
            "cfPositiveNoncontrib": 0, "triggeredNonReplValidTexels": 0,
            "negComponentTexels": 0,
            "levelGt0ValidCandidates": 0, "levelGt0ContribCandidates": 0,
            "chosenVsBilL0MaxAbsDiff": 0.0,
            "rcatContribCounts": {}, "rcatValidL0Counts": {},
            "diagUnknownValidL0Candidates": 0,
            "panelForeignMixedContribCandidates": 0}
    # populations[combo_key][scope][set_name] = TexelAccum
    pop = {}
    # splits[combo_key][split_name] = TexelAccum (allcomp+replvalid based)
    splits = {}
    percomp = {}  # combo_key -> comp str -> {"all": Accum, "affected": Accum}
    cand_mass = {}  # combo_key -> scope -> dict of sums
    split_extra = {}  # combo_key -> counters (mass shifts etc.)

    def get_pop(ckey, scope, set_name):
        return pop.setdefault(ckey, {}).setdefault(scope, {}).setdefault(set_name, TexelAccum())

    def add_cand(ckey, scope, partial_mask, drop_mask, wn, eb, keep, stage):
        d = cand_mass.setdefault(ckey, {}).setdefault(scope, {
            "partialN": 0, "partialWnEb": 0.0, "partialWnEbTrim": 0.0,
            "droppedN": 0, "droppedWnEb": 0.0, "droppedWnEbTrim": 0.0,
            "anchorPartialWnEb": 0.0, "contribPartialWnEb": 0.0})
        for mask, nk, ek in ((partial_mask, "partialN", "partialWnEb"),
                             (drop_mask, "droppedN", "droppedWnEb")):
            if np.any(mask):
                d[nk] += int(np.count_nonzero(mask))
                d[ek] += float(np.sum(wn[mask] * eb[mask]))
                d[ek + "Trim"] += float(np.sum(wn[mask & keep] * eb[mask & keep]))
        am = partial_mask & (stage == STAGE_ANCHOR)
        cm = partial_mask & (stage == STAGE_CONTRIBUTOR)
        d["anchorPartialWnEb"] += float(np.sum(wn[am] * eb[am])) if np.any(am) else 0.0
        d["contribPartialWnEb"] += float(np.sum(wn[cm] * eb[cm])) if np.any(cm) else 0.0

    for v in VARIANT_NAMES:
        st = variants[v]
        stat = static_cache[v]
        if not stat["covered_index_matches"]:
            suff["coveredIndexMismatchVariants"].append(v)
        comp = stat["comp"]
        suff["negComponentTexels"] += int(np.count_nonzero(comp < 0))
        class_code = stat["class_code"]
        for combo in COMBOS:
            pat, src = combo
            ckey = f"{pat}_{src}"
            truth = E84.field_rgb(stat["world"], comp, pat, st["params"])
            d = load_combo_bil(v, combo)
            eb = np.mean((d["bil"] - truth[None, :, :]) ** 2, axis=2)
            e_chosen = np.mean((d["chosen"] - truth[None, :, :]) ** 2, axis=2)
            # W87 gross error definition (bil arm): L0 -> eb, else chosen err.
            err_gross = np.where(d["level"] == 0, eb, e_chosen)
            wn = d["wn"]
            stage = d["stage"]
            valid = d["valid"]
            level = d["level"]
            rcat = d["rcat"]
            # sufficiency inventories (stored records only)
            suff["wnNonfinite"] += int(np.count_nonzero(~np.isfinite(wn)))
            suff["wnNegative"] += int(np.count_nonzero(wn < 0))
            suff["wnOverOne"] += int(np.count_nonzero(wn > 1.0 + 1e-6))
            wn_sum = wn.sum(axis=0)
            rv = d["replvalid"]
            suff["wnSumViolationsReplValid"] += int(
                np.count_nonzero(np.abs(wn_sum[rv] - 1.0) > WN_SUM_TOL)) if np.any(rv) else 0
            suff["wnSumViolationsNoBlend"] += int(
                np.count_nonzero(np.abs(wn_sum[~rv]) > WN_SUM_TOL)) if np.any(~rv) else 0
            accepted_mask = (stage == STAGE_ANCHOR) | (stage == STAGE_CONTRIBUTOR)
            suff["stageWnInconsistent"]["acceptedZeroWn"] += int(
                np.count_nonzero(accepted_mask & (wn <= 0)))
            suff["stageWnInconsistent"]["unselectedPositiveWn"] += int(
                np.count_nonzero(((stage == STAGE_DISAGREEMENT) | (stage == STAGE_CAP_DROPPED)) & (wn > 0)))
            suff["stageWnInconsistent"]["stage0PositiveWn"] += int(
                np.count_nonzero((stage == STAGE_NONE) & (wn > 0)))
            suff["stageWnInconsistent"]["stageOther"] += int(np.count_nonzero(stage > STAGE_CAP_DROPPED))
            acc_count = accepted_mask.sum(axis=0)
            suff["samplecountMismatchTexels"] += int(
                np.count_nonzero(acc_count != d["samplecount"].astype(np.int64)))
            anchor_is = stage == STAGE_ANCHOR
            anchor_count = anchor_is.sum(axis=0)
            anchor_view = np.where(anchor_is.any(axis=0), np.argmax(anchor_is, axis=0), -1)
            bad_anchor = rv & ((anchor_count != 1) | (anchor_view != d["bestview"]))
            suff["anchorBestviewMismatchTexels"] += int(np.count_nonzero(bad_anchor))
            baseline_recon = blend_colors(wn, d["chosen"])
            if np.any(rv):
                diff = np.abs(baseline_recon[rv] - d["repl"][rv])
                suff["reconMaxAbsDiff"] = max(suff["reconMaxAbsDiff"], float(diff.max()))
                suff["reconBadTexels"] += int(np.count_nonzero(diff.max(axis=1) > RECON_TOL))
            valid_l0 = valid & (level == 0)
            suff["diagUnknownValidL0Candidates"] += int(
                np.count_nonzero(valid_l0 & (class_code == 4)))
            suff["levelGt0ValidCandidates"] += int(np.count_nonzero(valid & (level > 0)))
            # policy (decision arrays only)
            try:
                pol = counterfactual_weights(valid, level, rcat, stage, wn)
            except ValueError as exc:
                fatal.append(f"policy failure {v}/{ckey}: {exc}")
                continue
            suff["levelGt0ContribCandidates"] += int(
                np.count_nonzero(pol["contrib"] & (level > 0)))
            suff["cfPositiveNoncontrib"] += int(
                np.count_nonzero((pol["wcf"] > 0) & ~pol["contrib"]))
            suff["triggeredNonReplValidTexels"] += int(
                np.count_nonzero(pol["affected"] & ~rv))
            for code in range(8):
                k = str(code)
                suff["rcatValidL0Counts"][k] = suff["rcatValidL0Counts"].get(k, 0) + int(
                    np.count_nonzero(valid_l0 & (rcat == code)))
                suff["rcatContribCounts"][k] = suff["rcatContribCounts"].get(k, 0) + int(
                    np.count_nonzero(pol["contrib"] & (rcat == code)))
            panel_mask_tex = comp == 0
            suff["panelForeignMixedContribCandidates"] += int(np.count_nonzero(
                pol["contrib"] & panel_mask_tex[None, :]
                & ((class_code == CLASS_FOREIGN) | (class_code == CLASS_MIXED))))
            if np.any(valid_l0):
                suff["chosenVsBilL0MaxAbsDiff"] = max(
                    suff["chosenVsBilL0MaxAbsDiff"],
                    float(np.max(np.abs(d["chosen"][valid_l0] - d["bil"][valid_l0]))))
            cf_blend = blend_colors(pol["wcf"], d["chosen"])
            unchanged = ~pol["affected"]
            if np.any(unchanged & rv):
                suff["unchangedTexelViolations"] += int(np.count_nonzero(
                    np.any(cf_blend[unchanged & rv] != baseline_recon[unchanged & rv], axis=1)))
            suff["cfNonfiniteTexels"] += int(np.count_nonzero(
                ~np.all(np.isfinite(cf_blend[rv]), axis=1))) if np.any(rv) else 0
            # per-texel errors (stored repl vs CF blend)
            mse_b, mae_b = texel_errors(d["repl"], truth)
            mse_c, mae_c = texel_errors(cf_blend, truth)
            gross_b_t = np.sum(wn * err_gross, axis=0)
            gross_c_t = np.sum(pol["wcf"] * err_gross, axis=0)
            keep = eb <= thr[combo]
            ev = evaluation_only_splits(pol, stage, class_code, wn)
            foreign_contrib_tex = np.any(
                pol["contrib"] & ((class_code == CLASS_FOREIGN) | (class_code == CLASS_MIXED)), axis=0)
            trimmed_tex = np.any(pol["partialAcc"] & keep, axis=0)
            aff = pol["affected"] & rv
            scopes = {"panel": panel_mask_tex & rv, "allcomp": (comp >= 0) & rv}
            for scope_name, scope_mask in scopes.items():
                get_pop(ckey, scope_name, "ALL").add(scope_mask, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "AFFECTED").add(scope_mask & aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "UNAFFECTED").add(scope_mask & ~aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "TRIMMED_TEXEL").add(scope_mask & trimmed_tex, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "TRIMMED_AFFECTED").add(scope_mask & trimmed_tex & aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                add_cand(ckey, scope_name,
                         pol["partialAcc"] & scope_mask[None, :],
                         pol["drop"] & scope_mask[None, :],
                         wn, eb, keep, stage)
            # evaluation-only splits (allcomp, replvalid)
            base_all = scopes["allcomp"]
            split_masks = {
                "falseClean": base_all & aff & ev["hasFalseClean"],
                "unknownPossible": base_all & aff & ev["hasUnknownTrigger"] & ~ev["hasFalseClean"],
                "cleanTriggerOnly": base_all & aff & ev["hasCleanTrigger"] & ~ev["hasFalseClean"] & ~ev["hasUnknownTrigger"],
                "anchorDropped": base_all & aff & ev["anchorDropped"],
                "anchorCleanRetained": base_all & aff & ev["anchorCleanRetained"],
                "contribTriggerOnly": base_all & aff & ~ev["anchorCleanRetained"],
                "depthStepForeign": base_all & aff & foreign_contrib_tex,
                "noForeignContrib": base_all & aff & ~foreign_contrib_tex,
                "panelAffected": scopes["panel"] & aff,
            }
            for sname, smask in split_masks.items():
                splits.setdefault(ckey, {}).setdefault(sname, TexelAccum()).add(
                    smask, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
            ex = split_extra.setdefault(ckey, {
                "shiftFalseCleanMass": 0.0, "shiftUnknownMass": 0.0,
                "shiftCleanMass": 0.0, "affectedTexels": 0,
                "droppedCandidates": 0, "droppedWnMass": 0.0})
            ex["shiftFalseCleanMass"] += float(np.sum(ev["shiftFalseCleanMass"][aff & base_all]))
            ex["shiftUnknownMass"] += float(np.sum(ev["shiftUnknownMass"][aff & base_all]))
            ex["shiftCleanMass"] += float(np.sum(ev["shiftCleanMass"][aff & base_all]))
            ex["affectedTexels"] += int(np.count_nonzero(aff & base_all))
            ex["droppedCandidates"] += int(np.count_nonzero(pol["drop"] & base_all[None, :]))
            ex["droppedWnMass"] += float(np.sum(pol["droppedMass"][aff & base_all]))
            # per-component (allcomp texels, replvalid)
            for c in range(len(COMPONENT_NAMES)):
                cmask = base_all & (comp == c)
                if not np.any(cmask):
                    continue
                entry = percomp.setdefault(ckey, {}).setdefault(
                    str(c), {"name": COMPONENT_NAMES[c], "all": TexelAccum(), "affected": TexelAccum()})
                entry["all"].add(cmask, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                entry["affected"].add(cmask & aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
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
    if suff["unchangedTexelViolations"] > 0:
        fatal.append(f"unchanged texel violations {suff['unchangedTexelViolations']}")
    if suff["cfNonfiniteTexels"] > 0:
        fatal.append(f"counterfactual nonfinite texels {suff['cfNonfiniteTexels']}")

    # Reproduction of DEV2 summary panel blend (bil arm) + conservation.
    populations = {}
    reproduction = {}
    conservation = []
    for ckey in sorted(pop):
        populations[ckey] = {}
        for scope in sorted(pop[ckey]):
            populations[ckey][scope] = {s: pop[ckey][scope][s].summary()
                                        for s in sorted(pop[ckey][scope])}
            alls = pop[ckey][scope]["ALL"].s
            parts = pop[ckey][scope]["AFFECTED"].s, pop[ckey][scope]["UNAFFECTED"].s
            ok = True
            worst = 0.0
            for f in alls:
                psum = parts[0][f] + parts[1][f]
                if f == "texels":
                    if psum != alls[f]:
                        ok = False
                    worst = max(worst, abs(psum - alls[f]))
                else:
                    rel = abs(psum - alls[f]) / max(abs(alls[f]), 1e-300) if alls[f] else abs(psum)
                    worst = max(worst, rel)
                    if rel > 1e-9 and abs(psum - alls[f]) > 1e-9:
                        ok = False
            conservation.append({"table": f"populations/{ckey}/{scope}/ALL=AFF+UNAFF",
                                 "ok": bool(ok), "worstRelativeDelta": float(worst)})
            if not ok:
                fatal.append(f"conservation failed {ckey}/{scope}")
        panel_all = populations[ckey]["panel"]["ALL"] if "panel" in populations[ckey] else None
        ref = ref_blend.get(ckey, {})
        if panel_all and ref:
            def relerr(a, b):
                return float(abs(a - b) / abs(b)) if b else None
            reproduction[ckey] = {
                "panelTexels": panel_all["texels"], "summaryPanelTexels": ref.get("panelTexels"),
                "netBase": panel_all["netBase"], "summaryNetBil": ref.get("netBil"),
                "netRelErr": relerr(panel_all["netBase"], ref.get("netBil")),
                "grossBase": panel_all["grossBase"], "summaryGrossBil": ref.get("grossBil"),
                "grossRelErr": relerr(panel_all["grossBase"], ref.get("grossBil"))}
            for rk in ("netRelErr", "grossRelErr"):
                v = reproduction[ckey][rk]
                if v is None or v > REPRO_REL_TOL:
                    fatal.append(f"summary reproduction {ckey} {rk}={v}")
        else:
            fatal.append(f"summary reproduction missing {ckey}")
    sufficiency["conservationOk"] = all(c["ok"] for c in conservation)
    sufficiency["conservationWorstRelativeDelta"] = (
        max((c["worstRelativeDelta"] for c in conservation), default=0.0))
    sufficiency["fatalFailures"] = fatal

    splits_out = {ck: {sn: acc.summary() for sn, acc in sorted(d.items())}
                  for ck, d in splits.items()}
    percomp_out = {}
    comp_aff_decision = {}
    for ck, comps in percomp.items():
        percomp_out[ck] = {}
        for cstr, e in sorted(comps.items(), key=lambda kv: int(kv[0])):
            percomp_out[ck][cstr] = {"name": e["name"], "all": e["all"].summary(),
                                     "affected": e["affected"].summary()}
            if ck == "sine_point":
                s = e["affected"].summary()
                comp_aff_decision[int(cstr)] = (s["netRatio"], s["texels"])

    def _pop_ratio(ckey, scope, set_name):
        try:
            return populations[ckey][scope][set_name]["netRatio"]
        except KeyError:
            return None

    def _split_ratio(ckey, name):
        try:
            return splits_out[ckey][name]["netRatio"]
        except KeyError:
            return None

    enough = not fatal
    label, gates = decide_label(
        enough,
        _pop_ratio("sine_point", "panel", "ALL"),
        _pop_ratio("sine_point", "panel", "TRIMMED_TEXEL"),
        _pop_ratio("sine_point", "panel", "AFFECTED"),
        _split_ratio("sine_point", "falseClean"),
        comp_aff_decision)
    receipt = {"schema": "w89_dev2_counterfactual_v1", "devRoot": str(dev_root),
               "freezeSha256": freeze_sha, "freezeFiles": len(freeze["files"]),
               "sufficiency": sufficiency, "conservation": conservation,
               "reproduction": reproduction, "populations": populations,
               "splits": splits_out, "splitExtra": split_extra,
               "perComponent": percomp_out, "candidateMasses": cand_mass,
               "decisionGates": gates, "decision": label,
               "primarySlice": "bil/sine_point/panel",
               "headlineClaimed": bool(enough),
               "elapsedSeconds": {"trim": trim_seconds, "main": main_seconds,
                                  "total": round(time.time() - t_start, 3)}}
    try:
        sha = write_strict_json_exclusive(out_path, receipt)
    except StrictJsonError as exc:
        print(f"ABORT receipt not strict JSON: {exc}")
        return 2
    print(f"[w89_analyze] decision={label} gates={gates} sha256={sha} "
          f"seconds={receipt['elapsedSeconds']}")
    return 0 if enough else 2


if __name__ == "__main__":
    raise SystemExit(main())
