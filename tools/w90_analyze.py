#!/usr/bin/env python3
"""W90 analyzer (evaluation only): exact signed attribution of the frozen
W89 depth-only counterfactual on retained W87 DEV2 stored production
bilinear records.

Frozen spec: Docs/07_validation/w90_preregistration.md. Bilinear run
only; renorm arm never read; W89 policy imported unchanged
(tools/w89_policy.py). Truth/component classes/footprint codes score
and categorise after weights are fixed; footprint codes never feed the
policy. Hash-bound inputs in FREEZE.json (tools/w90_freeze.py) are
verified before any result; any mismatch, non-DEV2 root, or existing
output refuses.

Exit: 0 = sufficient records, 2 = refused or RECORDS_INSUFFICIENT.
"""
import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w84_evaluate as E84  # noqa: E402
from w88_analyze import compute_class_codes, tri_component_map  # noqa: E402
from w88_verdict import (  # noqa: E402
    FinalizationError, StrictJsonError, load_strict_json, sha256_file,
    write_strict_json_exclusive,
)
from w89_analyze import DEV_ROOT, TexelAccum, _combo_files  # noqa: E402
from w89_policy import (  # noqa: E402
    CLASS_CLEAN, CLASS_FOREIGN, CLASS_MIXED, RCAT_PARTIAL, STAGE_ANCHOR,
    STAGE_CONTRIBUTOR, blend_colors, counterfactual_weights,
    texel_errors,
)
from w90_attribution import (  # noqa: E402
    FP_ACCEPT, TERM_NAMES, audit_fp_source, concentration_shares,
    decompose_groups, decide_w90, evidence_signature, exact_world_key,
    fp_categories, group_indices_by_key, group_masks, group_vectors,
    guard_gates_for_combo, pearson, positive_negative_sums,
    representative_indices, rounded_world_key,
)

REPO = Path(__file__).resolve().parent.parent
W89_RECEIPT = Path("D:/ARCMesh/W89-analysis-20261212/evidence/w89_results.json")
VARIANT_NAMES = list(E84.VARIANT_NAMES)
COMPONENT_NAMES = list(E84.COMPONENT_NAMES)
COMBOS = (("sine", "point"), ("sine", "int"))
CODE_FILES = ["tools/w90_analyze.py", "tools/w90_attribution.py",
              "tools/w90_freeze.py", "tools/w90_test.py",
              "tools/w90_finalize.py",
              "Docs/07_validation/w90_preregistration.md",
              "tools/w89_policy.py", "tools/w89_analyze.py",
              "tools/w88_analyze.py", "tools/w88_verdict.py",
              "tools/w84_evaluate.py", "tools/w81_evaluate.py",
              "tools/w82_evaluate.py", "tools/w87_probe.cpp"]
RECON_TOL = 1e-5
WN_SUM_TOL = 1e-4
REPRO_REL_TOL = 1e-4
W89_REPRO_REL_TOL = 1e-6
FP_SOURCE = REPO / "tools" / "w87_probe.cpp"

RECORD_NUM = ("delta", "deltaStored", "mech1", "mech2", "mech3",
              "cancelDR", "normD", "normR", "netBaseRecon", "netCFRecon",
              "retainedSum", "droppedMass")
RECORD_INT = ("variantIdx", "texelIdx", "comp", "fpCat", "fpTrigCat",
              "nF", "nC", "nO", "nD", "nRetain", "nSafeRetain")
RECORD_BOOL = ("hasF", "hasC", "hasO", "cleanOnly", "anchorDropped",
               "anchorCleanRetained", "contribTriggerOnly",
               "droppedAnchorAny", "droppedContribAny",
               "hasFAnchor", "hasFContrib")


def dev2_bil_input_files_w90(dev_root):
    """Deterministic DEV2 bilinear-run input list (same 298 as W89)."""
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


def all_input_files(dev_root):
    return dev2_bil_input_files_w90(dev_root) + [W89_RECEIPT] + code_input_files()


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
    expected = all_input_files(DEV_ROOT)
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


def _ratio(num, den):
    return float(num / den) if den else None


def _relerr(a, b):
    if a is None or b is None:
        return None
    return float(abs(a - b) / abs(b)) if b else float(abs(a - b))


def summarize_subset(rec, mask):
    """Signed attribution summary over a boolean record mask."""
    idx = np.nonzero(mask)[0]
    out = {"records": int(idx.size)}
    if idx.size == 0:
        out.update({"deltaNet": 0.0, "deltaPos": 0.0, "deltaNeg": 0.0,
                    "netBaseRecon": 0.0, "netCFRecon": 0.0,
                    "netRatioRecon": None, "storedDeltaNet": 0.0})
        for m in ("mech1", "mech2", "mech3"):
            out[m] = {"pos": 0.0, "neg": 0.0, "net": 0.0, "nPos": 0, "nNeg": 0}
        out["termsNet"] = {t: 0.0 for t in TERM_NAMES}
        out["cancelDR"] = 0.0
        out["normD"] = 0.0
        out["normR"] = 0.0
        return out
    delta = rec["delta"][idx]
    pn = positive_negative_sums(delta)
    out["deltaNet"] = pn["net"]
    out["deltaPos"] = pn["pos"]
    out["deltaNeg"] = pn["neg"]
    out["nHarmTexels"] = pn["nPos"]
    out["nBenefitTexels"] = pn["nNeg"]
    nb = float(np.sum(rec["netBaseRecon"][idx]))
    nc = float(np.sum(rec["netCFRecon"][idx]))
    out["netBaseRecon"] = nb
    out["netCFRecon"] = nc
    out["netRatioRecon"] = _ratio(nc, nb)
    out["storedDeltaNet"] = float(np.sum(rec["deltaStored"][idx]))
    for m in ("mech1", "mech2", "mech3"):
        out[m] = positive_negative_sums(rec[m][idx])
    out["termsNet"] = {t: float(np.sum(rec[t][idx])) for t in TERM_NAMES}
    out["cancelDR"] = float(np.sum(rec["cancelDR"][idx]))
    out["normD"] = float(np.sum(rec["normD"][idx]))
    out["normR"] = float(np.sum(rec["normR"][idx]))
    return out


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
    out_path = evidence / "evidence" / "w90_results.json"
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
    ref_obj = json.loads((dev_root / "results" / "summary.json")
                         .read_bytes().decode("utf-8"))
    ref_trim = ref_obj.get("pooledTrimmed", {})
    ref_blend = ref_obj.get("blendAttribution", {})
    try:
        w89_receipt = load_strict_json(W89_RECEIPT)
    except (StrictJsonError, OSError) as exc:
        w89_receipt = None
        fatal.append(f"W89 receipt unreadable: {exc}")

    # --- fp geometry-only source audit (hash-frozen text) ---
    fp_text = FP_SOURCE.read_text(encoding="utf-8", errors="strict")
    fp_audit = audit_fp_source(fp_text)
    sufficiency["fpAudit"] = fp_audit
    if not fp_audit["ok"]:
        fatal.append("fp source audit failed")

    variants = {}
    params_ref = None
    params_identical = True
    for vi, v in enumerate(VARIANT_NAMES):
        geom = json.loads((dev_root / "geometry" / v / "geometry.json")
                          .read_text(encoding="utf-8"))
        if params_ref is None:
            params_ref = geom["params"]
        elif geom["params"] != params_ref:
            params_identical = False
        tc, ntri = tri_component_map(geom)
        variants[v] = {"index": vi, "geom": geom, "params": geom["params"],
                       "tri_comp": tc, "ntri": ntri,
                       "nviews": len(geom["bakeCameras"]),
                       "bake_dims": [(c["width"], c["height"])
                                     for c in geom["bakeCameras"]],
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
            "fpcat": read_bin_exact(f["viewfpcat"], np.uint8, (n * nt,)).reshape(n, nt),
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
                "covered_index_matches": bool(
                    np.array_equal(cidx, np.nonzero(covered)[0]))}

    # --- trim pass (identical to W89) ---
    t_trim0 = time.time()
    thr = {}
    trim_info = {}
    static_cache = {v: load_static_bil(v) for v in VARIANT_NAMES}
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
        receipt = {"schema": "w90_dev2_attribution_v1", "devRoot": str(dev_root),
                   "freezeSha256": freeze_sha, "sufficiency": sufficiency,
                   "decision": "W90_RECORDS_INSUFFICIENT", "headlineClaimed": False}
        write_strict_json_exclusive(out_path, receipt)
        print(f"[w90_analyze] INSUFFICIENT trim/audit stage: {fatal}")
        return 2

    # --- main pass ---
    t_main0 = time.time()
    suff = {"wnNonfinite": 0, "wnNegative": 0, "wnOverOne": 0,
            "wnSumViolationsReplValid": 0,
            "stageWnInconsistent": {"acceptedZeroWn": 0, "unselectedPositiveWn": 0,
                                    "stage0PositiveWn": 0, "stageOther": 0},
            "samplecountMismatchTexels": 0, "anchorBestviewMismatchTexels": 0,
            "coveredIndexMismatchVariants": [],
            "reconMaxAbsDiff": 0.0, "reconBadTexels": 0,
            "unchangedTexelViolations": 0, "cfNonfiniteTexels": 0,
            "triggeredNonReplValidTexels": 0, "negComponentTexels": 0,
            "levelGt0ValidCandidates": 0,
            "fpCrossComboMismatch": 0, "fpCrossComboChecked": 0,
            "retainedMissingCandidates": 0, "retainedUnknownCandidates": 0,
            "partitionViolations": 0,
            "decompMaxAbsDiff": 0.0, "decompMaxAbsDelta": 0.0,
            "groupedVsBlendMaxAbsDiff": 0.0}
    pop = {}
    percomp_stored = {}
    fp_hist = {}          # (combo_key, popname) -> [9] retained code counts
    fp_hist_class = {}    # (combo_key, classname) -> [9] retained counts
    chunks = {f"{c[0]}_{c[1]}": [] for c in COMBOS}
    sig_chunks = {k: [] for k in chunks}
    world_chunks = {k: [] for k in chunks}

    def get_pop(ckey, scope, set_name):
        return pop.setdefault(ckey, {}).setdefault(scope, {}).setdefault(set_name, TexelAccum())

    def add_fp_hist(ckey, popname, mask_views, fpcat):
        key = (ckey, popname)
        hist = fp_hist.setdefault(key, [0] * 9)
        if np.any(mask_views):
            bc = np.bincount(np.asarray(fpcat)[mask_views].astype(np.int64), minlength=9)
            for i in range(9):
                hist[i] += int(bc[i]) if i < bc.size else 0

    for v in VARIANT_NAMES:
        st = variants[v]
        stat = static_cache[v]
        if not stat["covered_index_matches"]:
            suff["coveredIndexMismatchVariants"].append(v)
        comp = stat["comp"]
        world_all = stat["world"]
        suff["negComponentTexels"] += int(np.count_nonzero(comp < 0))
        class_code = stat["class_code"]
        fp_point = None
        for combo in COMBOS:
            pat, src = combo
            ckey = f"{pat}_{src}"
            truth = E84.field_rgb(world_all, comp, pat, st["params"])
            d = load_combo_bil(v, combo)
            eb = np.mean((d["bil"] - truth[None, :, :]) ** 2, axis=2)
            e_chosen = np.mean((d["chosen"] - truth[None, :, :]) ** 2, axis=2)
            err_gross = np.where(d["level"] == 0, eb, e_chosen)
            wn, stage, valid = d["wn"], d["stage"], d["valid"]
            level, rcat, fpcat = d["level"], d["rcat"], d["fpcat"]
            rv = d["replvalid"]
            if src == "point":
                fp_point = fpcat.copy()
            elif fp_point is not None:
                suff["fpCrossComboChecked"] += int(fpcat.size)
                suff["fpCrossComboMismatch"] += int(np.count_nonzero(fpcat != fp_point))
            # sufficiency inventories (fatal-relevant subset of W89)
            suff["wnNonfinite"] += int(np.count_nonzero(~np.isfinite(wn)))
            suff["wnNegative"] += int(np.count_nonzero(wn < 0))
            suff["wnOverOne"] += int(np.count_nonzero(wn > 1.0 + 1e-6))
            wn_sum = wn.sum(axis=0)
            if np.any(rv):
                suff["wnSumViolationsReplValid"] += int(
                    np.count_nonzero(np.abs(wn_sum[rv] - 1.0) > WN_SUM_TOL))
            accepted_mask = (stage == STAGE_ANCHOR) | (stage == STAGE_CONTRIBUTOR)
            suff["stageWnInconsistent"]["acceptedZeroWn"] += int(
                np.count_nonzero(accepted_mask & (wn <= 0)))
            suff["stageWnInconsistent"]["unselectedPositiveWn"] += int(
                np.count_nonzero(((stage == 3) | (stage == 4)) & (wn > 0)))
            suff["stageWnInconsistent"]["stage0PositiveWn"] += int(
                np.count_nonzero((stage == 0) & (wn > 0)))
            suff["stageWnInconsistent"]["stageOther"] += int(np.count_nonzero(stage > 4))
            suff["samplecountMismatchTexels"] += int(np.count_nonzero(
                accepted_mask.sum(axis=0) != d["samplecount"].astype(np.int64)))
            anchor_is = stage == STAGE_ANCHOR
            anchor_view = np.where(anchor_is.any(axis=0), np.argmax(anchor_is, axis=0), -1)
            bad_anchor = rv & ((anchor_is.sum(axis=0) != 1) | (anchor_view != d["bestview"]))
            suff["anchorBestviewMismatchTexels"] += int(np.count_nonzero(bad_anchor))
            baseline_recon = blend_colors(wn, d["chosen"])
            if np.any(rv):
                diff = np.abs(baseline_recon[rv] - d["repl"][rv])
                suff["reconMaxAbsDiff"] = max(suff["reconMaxAbsDiff"], float(diff.max()))
                suff["reconBadTexels"] += int(np.count_nonzero(diff.max(axis=1) > RECON_TOL))
            suff["levelGt0ValidCandidates"] += int(np.count_nonzero(valid & (level > 0)))
            try:
                pol = counterfactual_weights(valid, level, rcat, stage, wn)
            except ValueError as exc:
                fatal.append(f"policy failure {v}/{ckey}: {exc}")
                continue
            suff["triggeredNonReplValidTexels"] += int(
                np.count_nonzero(pol["affected"] & ~rv))
            cf_blend = blend_colors(pol["wcf"], d["chosen"])
            unchanged = ~pol["affected"]
            if np.any(unchanged & rv):
                suff["unchangedTexelViolations"] += int(np.count_nonzero(np.any(
                    cf_blend[unchanged & rv] != baseline_recon[unchanged & rv], axis=1)))
            if np.any(rv):
                suff["cfNonfiniteTexels"] += int(np.count_nonzero(
                    ~np.all(np.isfinite(cf_blend[rv]), axis=1)))
            # stored-based errors (W89 reproduction)
            mse_b, mae_b = texel_errors(d["repl"], truth)
            mse_c, mae_c = texel_errors(cf_blend, truth)
            gross_b_t = np.sum(wn * err_gross, axis=0)
            gross_c_t = np.sum(pol["wcf"] * err_gross, axis=0)
            keep = eb <= thr[combo]
            trimmed_tex = np.any(pol["partialAcc"] & keep, axis=0)
            aff = pol["affected"] & rv
            scopes = {"panel": (comp == 0) & rv, "allcomp": (comp >= 0) & rv}
            for scope_name, scope_mask in scopes.items():
                get_pop(ckey, scope_name, "ALL").add(scope_mask, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "AFFECTED").add(scope_mask & aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "UNAFFECTED").add(scope_mask & ~aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                get_pop(ckey, scope_name, "TRIMMED_TEXEL").add(scope_mask & trimmed_tex, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
            for c in range(len(COMPONENT_NAMES)):
                cmask = scopes["allcomp"] & (comp == c)
                if not np.any(cmask):
                    continue
                entry = percomp_stored.setdefault(ckey, {}).setdefault(
                    str(c), {"name": COMPONENT_NAMES[c], "all": TexelAccum(), "affected": TexelAccum()})
                entry["all"].add(cmask, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
                entry["affected"].add(cmask & aff, mse_b, mse_c, mae_b, mae_c, gross_b_t, gross_c_t)
            # --- decomposition (grouped recon space) ---
            masks = group_masks(pol["retain"], pol["drop"], class_code)
            union_ret = masks["F"] | masks["C"] | masks["O"]
            if not bool(np.array_equal(union_ret, pol["retain"])) \
                    or bool(np.any(masks["F"] & masks["C"])) \
                    or bool(np.any(masks["F"] & masks["O"])) \
                    or bool(np.any(masks["C"] & masks["O"])):
                suff["partitionViolations"] += 1
            suff["retainedMissingCandidates"] += int(np.count_nonzero(
                pol["retain"] & (class_code == 1)))
            suff["retainedUnknownCandidates"] += int(np.count_nonzero(
                pol["retain"] & (class_code == 4)))
            errors = d["chosen"] - truth[None, :, :]
            vecs = group_vectors(wn, errors, masks)
            dec = decompose_groups(vecs["F"], vecs["C"], vecs["O"], vecs["D"],
                                   pol["affected"], pol["retainedSum"])
            gR = vecs["F"] + vecs["C"] + vecs["O"]
            e_base_grp = gR + vecs["D"]
            e_cf_grp = dec["lamR"][:, None] * gR + np.where(pol["affected"], 0.0, 1.0)[:, None] * vecs["D"]
            delta_indep = (np.sum(e_cf_grp ** 2, axis=-1)
                           - np.sum(e_base_grp ** 2, axis=-1)) / 3.0
            if np.any(rv):
                suff["decompMaxAbsDiff"] = max(
                    suff["decompMaxAbsDiff"],
                    float(np.max(np.abs(dec["delta"][rv] - delta_indep[rv]))))
                suff["decompMaxAbsDelta"] = max(
                    suff["decompMaxAbsDelta"], float(np.max(np.abs(delta_indep[rv]))))
            mse_base_recon = np.mean((baseline_recon - truth) ** 2, axis=-1)
            mse_cf_recon = np.mean((cf_blend - truth) ** 2, axis=-1)
            delta_blend = mse_cf_recon - mse_base_recon
            if np.any(aff):
                suff["groupedVsBlendMaxAbsDiff"] = max(
                    suff["groupedVsBlendMaxAbsDiff"],
                    float(np.max(np.abs(dec["delta"][aff] - delta_blend[aff]))))
            # fp histograms (retained views, per population texels)
            for popname, tmask in (("panelAffected", scopes["panel"] & aff),
                                   ("discAffected", scopes["allcomp"] & (comp == 16) & aff),
                                   ("allcompAffected", scopes["allcomp"] & aff),
                                   ("allRetained", np.ones_like(rv))):
                add_fp_hist(ckey, popname, pol["retain"] & tmask[None, :], fpcat)
            for cname, cmask_v in (("foreign", masks["F"]), ("clean", masks["C"]),
                                   ("other", masks["O"]), ("dropped", masks["D"])):
                key = (ckey, cname)
                hist = fp_hist_class.setdefault(key, [0] * 9)
                if np.any(cmask_v):
                    bc = np.bincount(np.asarray(fpcat)[cmask_v].astype(np.int64), minlength=9)
                    for i in range(9):
                        hist[i] += int(bc[i]) if i < bc.size else 0
            # --- affected records for attribution tables ---
            rec_mask = aff & (comp >= 0)
            idx = np.nonzero(rec_mask)[0]
            if idx.size == 0:
                continue
            fp_cat = fp_categories(pol["retain"], fpcat)
            fp_trig_cat = fp_categories(pol["retain"] & pol["triggerClean"], fpcat)
            anchor_clean_ret = np.any(pol["retain"] & pol["triggerClean"] & anchor_is, axis=0)
            rec = {
                "variantIdx": np.full(idx.size, st["index"], dtype=np.int64),
                "texelIdx": idx.astype(np.int64),
                "comp": comp[idx].astype(np.int64),
                "delta": dec["delta"][idx].astype(np.float64),
                "deltaStored": (mse_c - mse_b)[idx].astype(np.float64),
                "mech1": dec["mech1"][idx], "mech2": dec["mech2"][idx],
                "mech3": dec["mech3"][idx],
                "cancelDR": dec["cancelDR"][idx], "normD": dec["normD"][idx],
                "normR": dec["normR"][idx],
                "netBaseRecon": mse_base_recon[idx], "netCFRecon": mse_cf_recon[idx],
                "retainedSum": pol["retainedSum"][idx], "droppedMass": pol["droppedMass"][idx],
                "fpCat": fp_cat[idx].astype(np.int64),
                "fpTrigCat": fp_trig_cat[idx].astype(np.int64),
                "nF": np.sum(masks["F"], axis=0)[idx].astype(np.int64),
                "nC": np.sum(masks["C"], axis=0)[idx].astype(np.int64),
                "nO": np.sum(masks["O"], axis=0)[idx].astype(np.int64),
                "nD": np.sum(masks["D"], axis=0)[idx].astype(np.int64),
                "nRetain": np.sum(pol["retain"], axis=0)[idx].astype(np.int64),
                "nSafeRetain": np.sum(pol["retain"] & (fpcat == FP_ACCEPT), axis=0)[idx].astype(np.int64),
                "hasF": np.any(masks["F"], axis=0)[idx],
                "hasC": np.any(masks["C"], axis=0)[idx],
                "hasO": np.any(masks["O"], axis=0)[idx],
                "anchorDropped": np.any(pol["drop"] & anchor_is, axis=0)[idx],
                "anchorCleanRetained": anchor_clean_ret[idx],
                "droppedAnchorAny": np.any(pol["drop"] & anchor_is, axis=0)[idx],
                "droppedContribAny": np.any(pol["drop"] & (stage == STAGE_CONTRIBUTOR), axis=0)[idx],
                "hasFAnchor": np.any(masks["F"] & anchor_is, axis=0)[idx],
                "hasFContrib": np.any(masks["F"] & (stage == STAGE_CONTRIBUTOR), axis=0)[idx],
            }
            rec["cleanOnly"] = (~rec["hasF"]) & (~rec["hasO"]) & rec["hasC"]
            rec["contribTriggerOnly"] = (~rec["anchorCleanRetained"])
            for tname in TERM_NAMES:
                rec[tname] = dec[tname][idx]
            sigs = []
            for t in idx:
                sigs.append(evidence_signature(
                    valid[:, t], level[:, t], rcat[:, t], stage[:, t], fpcat[:, t],
                    class_code[:, t], wn[:, t], d["chosen"][:, t, :]))
            chunks[ckey].append(rec)
            sig_chunks[ckey].append(sigs)
            world_chunks[ckey].append(world_all[idx].copy())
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
    if suff["partitionViolations"] > 0:
        fatal.append(f"group partition violations {suff['partitionViolations']}")
    decomp_tol = 1e-9 + 1e-9 * suff["decompMaxAbsDelta"]
    if suff["decompMaxAbsDiff"] > decomp_tol:
        fatal.append(f"decomposition conservation diff {suff['decompMaxAbsDiff']} > {decomp_tol}")

    # Stored populations + DEV2 summary / W89 receipt reproduction.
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
        panel_all = populations[ckey]["panel"]["ALL"]
        ref = ref_blend.get(ckey, {})
        if ref:
            reproduction[ckey] = {
                "netRelErrVsDEV2Summary": _relerr(panel_all["netBase"], ref.get("netBil")),
                "grossRelErrVsDEV2Summary": _relerr(panel_all["grossBase"], ref.get("grossBil"))}
            for rk, rv_ in reproduction[ckey].items():
                if rv_ is None or rv_ > REPRO_REL_TOL:
                    fatal.append(f"DEV2 summary reproduction {ckey} {rk}={rv_}")
        else:
            fatal.append(f"DEV2 summary reproduction missing {ckey}")
    sufficiency["conservationOk"] = all(c["ok"] for c in conservation)
    sufficiency["conservationWorstRelativeDelta"] = (
        max((c["worstRelativeDelta"] for c in conservation), default=0.0))
    sufficiency["decompTol"] = float(decomp_tol)

    # W89 receipt reproduction (stored-based ratios).
    w89_repro = {}
    if w89_receipt is not None:
        wrec_pop = w89_receipt.get("populations", {})
        wrec_comp = w89_receipt.get("perComponent", {})
        for ckey in ("sine_point", "sine_int"):
            entry = {}
            for set_name in ("ALL", "AFFECTED", "TRIMMED_TEXEL"):
                got = populations.get(ckey, {}).get("panel", {}).get(set_name, {})
                want = wrec_pop.get(ckey, {}).get("panel", {}).get(set_name, {})
                entry[f"panel{set_name}NetRatioRelErr"] = _relerr(
                    got.get("netRatio"), want.get("netRatio"))
                entry[f"panel{set_name}NetBaseRelErr"] = _relerr(
                    got.get("netBase"), want.get("netBase"))
            got_disc = percomp_stored.get(ckey, {}).get("16", {}).get("affected")
            got_ratio = got_disc.summary()["netRatio"] if got_disc is not None else None
            want_disc = wrec_comp.get(ckey, {}).get("16", {}).get("affected", {})
            entry["discFrontAffectedNetRatio"] = got_ratio
            entry["discFrontAffectedNetRatioW89"] = want_disc.get("netRatio")
            entry["discFrontAffectedNetRatioRelErr"] = _relerr(
                got_ratio, want_disc.get("netRatio"))
            w89_repro[ckey] = entry
            for rk, rv_ in entry.items():
                if rk.endswith("RelErr") and (rv_ is None or rv_ > W89_REPRO_REL_TOL):
                    fatal.append(f"W89 reproduction {ckey} {rk}={rv_}")
    else:
        fatal.append("W89 receipt missing for reproduction")

    # --- assemble affected records per combo ---
    records = {}
    for ckey, clist in chunks.items():
        if clist:
            rec = {k: np.concatenate([ch[k] for ch in clist]) for k in clist[0]}
            rec["world"] = np.concatenate(world_chunks[ckey], axis=0)
            sigs = [s for chunk in sig_chunks[ckey] for s in chunk]
        else:
            rec = {k: np.zeros(0) for k in RECORD_NUM + RECORD_INT + RECORD_BOOL + TERM_NAMES}
            rec["world"] = np.zeros((0, 3))
            sigs = []
        rec["sig"] = sigs
        records[ckey] = rec

    # --- attribution tables ---
    tables = {}
    dedup_tables = {}
    guard_inputs = {}
    for ckey in ("sine_point", "sine_int"):
        rec = records[ckey]
        comp_a = rec["comp"]
        allm = np.ones(comp_a.size, dtype=bool)
        panelm = comp_a == 0
        discm = comp_a == 16
        pops = {
            "ALLCOMP_AFFECTED": allm,
            "PANEL_AFFECTED": panelm,
            "DISC_FRONT_AFFECTED": discm,
            "DISC_NO_FOREIGN": discm & (~rec["hasF"]),
            "DISC_CLEAN_ONLY": discm & rec["cleanOnly"],
            "DISC_FOREIGN_PRESENT": discm & rec["hasF"],
            "PANEL_NO_FOREIGN": panelm & (~rec["hasF"]),
        }
        t_entry = {}
        for pname, pmask in pops.items():
            s = summarize_subset(rec, pmask)
            # fp splits (primary retained + trigger secondary)
            for prefix, carr in (("fp", rec["fpCat"]), ("fpTrig", rec["fpTrigCat"])):
                for ci, cname in enumerate(("allSafe", "someSafe", "noneSafe")):
                    sub = summarize_subset(rec, pmask & (carr == ci))
                    s[f"{prefix}_{cname}"] = {"records": sub["records"],
                                              "deltaNet": sub["deltaNet"],
                                              "deltaPos": sub["deltaPos"],
                                              "deltaNeg": sub["deltaNeg"],
                                              "mech1Net": sub["mech1"]["net"],
                                              "mech2Net": sub["mech2"]["net"],
                                              "mech3Net": sub["mech3"]["net"],
                                              "hasFRecords": int(np.count_nonzero(
                                                  pmask & (carr == ci) & rec["hasF"]))}
            # not-allSafe aggregates
            sub_na = summarize_subset(rec, pmask & (rec["fpCat"] != 0))
            s["fp_notAllSafe"] = {"records": sub_na["records"], "deltaNet": sub_na["deltaNet"],
                                  "deltaPos": sub_na["deltaPos"], "deltaNeg": sub_na["deltaNeg"]}
            for aname, amask in (("anchorDropped", rec["anchorDropped"]),
                                 ("anchorCleanRetained", rec["anchorCleanRetained"]),
                                 ("contribTriggerOnly", rec["contribTriggerOnly"]),
                                 ("dropAnchorOnly", rec["droppedAnchorAny"] & (~rec["droppedContribAny"])),
                                 ("dropContribOnly", rec["droppedContribAny"] & (~rec["droppedAnchorAny"])),
                                 ("dropBothStages", rec["droppedAnchorAny"] & rec["droppedContribAny"]),
                                 ("foreignPresent", rec["hasF"]),
                                 ("noForeign", ~rec["hasF"])):
                sub = summarize_subset(rec, pmask & amask)
                s[f"split_{aname}"] = {"records": sub["records"], "deltaNet": sub["deltaNet"],
                                       "deltaPos": sub["deltaPos"], "mech1Net": sub["mech1"]["net"],
                                       "mech2Net": sub["mech2"]["net"], "mech3Net": sub["mech3"]["net"]}
            s["concentration"] = concentration_shares(rec["delta"][pmask]) \
                if np.any(pmask) else concentration_shares(np.zeros(0))
            t_entry[pname] = s
        # per-component affected
        percomp = {}
        for c in range(len(COMPONENT_NAMES)):
            cm = comp_a == c
            s = summarize_subset(rec, cm)
            s["name"] = COMPONENT_NAMES[c]
            s["fpCounts"] = {n: int(np.count_nonzero(cm & (rec["fpCat"] == i)))
                             for i, n in enumerate(("allSafe", "someSafe", "noneSafe"))}
            s["hasFRecords"] = int(np.count_nonzero(cm & rec["hasF"]))
            percomp[str(c)] = s
        t_entry["perComponentAffected"] = percomp
        tables[ckey] = t_entry

        # --- dedup / independent events ---
        n_rec = comp_a.size
        exact_keys = [exact_world_key(rec["world"][i], int(comp_a[i])) for i in range(n_rec)]
        round_keys = [rounded_world_key(rec["world"][i], int(comp_a[i])) for i in range(n_rec)]
        groups = group_indices_by_key(exact_keys)
        reps = representative_indices(exact_keys)
        rep_mask_full = np.zeros(n_rec, dtype=bool)
        rep_mask_full[reps] = True if reps else rep_mask_full
        harm_idx = np.nonzero(rec["delta"] > 0)[0]
        disc_harm_keys = {exact_keys[i] for i in harm_idx if comp_a[i] == 16}
        panel_keys = {exact_keys[i] for i in np.nonzero(panelm)[0]}
        sizes = {}
        for idxs in groups.values():
            sizes[len(idxs)] = sizes.get(len(idxs), 0) + 1
        multi = [idxs for idxs in groups.values() if len(idxs) > 1]
        sig_ident = fp_ident = delta_ident = 0
        sigs = rec["sig"]
        for idxs in multi:
            if len({sigs[i] for i in idxs}) == 1:
                sig_ident += 1
            if len({int(rec["fpCat"][i]) for i in idxs}) == 1:
                fp_ident += 1
            dvals = rec["delta"][idxs]
            if float(np.max(dvals) - np.min(dvals)) <= 1e-12:
                delta_ident += 1
        # pairwise variant delta correlations on matched exact keys (per pop)
        key_variant_delta = {}
        for i in range(n_rec):
            key_variant_delta.setdefault(exact_keys[i], {}).setdefault(
                int(rec["variantIdx"][i]), []).append(float(rec["delta"][i]))
        pair_corr = []
        for va, vb in combinations(range(len(VARIANT_NAMES)), 2):
            row = {"variantA": VARIANT_NAMES[va], "variantB": VARIANT_NAMES[vb]}
            for popname, cmask_vals in (("panel", panelm), ("disc", discm)):
                xs, ys = [], []
                for key, vmap in key_variant_delta.items():
                    if key[1] != (0 if popname == "panel" else 16):
                        continue
                    if va in vmap and vb in vmap:
                        xs.append(float(np.mean(vmap[va])))
                        ys.append(float(np.mean(vmap[vb])))
                if len(xs) >= 2:
                    row[popname] = {"matchedKeys": int(len(xs)),
                                    "pearson": pearson(xs, ys),
                                    "identicalFrac": float(np.mean(
                                        np.abs(np.asarray(xs) - np.asarray(ys)) <= 1e-12))}
                else:
                    row[popname] = {"matchedKeys": int(len(xs)), "pearson": None,
                                    "identicalFrac": None}
            pair_corr.append(row)
        panel_rep = summarize_subset(rec, panelm & rep_mask_full)
        disc_rep = summarize_subset(rec, discm & rep_mask_full)
        dedup_tables[ckey] = {
            "records": int(n_rec),
            "distinctExactKeys": int(len(groups)),
            "distinctRounded9Keys": int(len(set(round_keys))),
            "groupSizeHistogram": {str(k): int(sizes[k]) for k in sorted(sizes)},
            "multiRepeatGroups": int(len(multi)),
            "multiRepeatEvidenceIdenticalFrac": _ratio(sig_ident, len(multi)),
            "multiRepeatFpIdenticalFrac": _ratio(fp_ident, len(multi)),
            "multiRepeatDeltaIdenticalFrac": _ratio(delta_ident, len(multi)),
            "panelExactKeys": int(len(panel_keys)),
            "discHarmExactKeys": int(len(disc_harm_keys)),
            "panelRepDeltaNet": panel_rep["deltaNet"],
            "panelRepDeltaPos": panel_rep["deltaPos"],
            "discRepDeltaNet": disc_rep["deltaNet"],
            "discRepDeltaPos": disc_rep["deltaPos"],
            "discRepConcentrationPos": concentration_shares(
                rec["delta"][discm & rep_mask_full])["pos"] if np.any(discm & rep_mask_full)
            else concentration_shares(np.zeros(0))["pos"],
            "pairwiseVariantCorrelations": pair_corr,
        }
        guard_inputs[ckey] = {
            "panel_delta": t_entry["PANEL_AFFECTED"]["deltaNet"],
            "panel_allsafe_delta": t_entry["PANEL_AFFECTED"]["fp_allSafe"]["deltaNet"],
            "disc_delta": t_entry["DISC_FRONT_AFFECTED"]["deltaNet"],
            "disc_allsafe_delta": t_entry["DISC_FRONT_AFFECTED"]["fp_allSafe"]["deltaNet"],
            "disc_notallsafe_delta": t_entry["DISC_FRONT_AFFECTED"]["fp_notAllSafe"]["deltaNet"],
            "disc_pos": t_entry["DISC_FRONT_AFFECTED"]["deltaPos"],
            "disc_notallsafe_pos": t_entry["DISC_FRONT_AFFECTED"]["fp_notAllSafe"]["deltaPos"],
            "disc_mech1": t_entry["DISC_FRONT_AFFECTED"]["mech1"]["net"],
            "disc_harm_keys": int(len(disc_harm_keys)),
            "panel_keys": int(len(panel_keys)),
        }

    # cross-combo correlation (matched variant+texel, disc records in both)
    cross_combo = {}
    rec_p, rec_i = records["sine_point"], records["sine_int"]
    map_i = {(int(rec_i["variantIdx"][k]), int(rec_i["texelIdx"][k])): k
             for k in range(rec_i["comp"].size)}
    matched_p, matched_i = [], []
    for k in range(rec_p["comp"].size):
        j = map_i.get((int(rec_p["variantIdx"][k]), int(rec_p["texelIdx"][k])))
        if j is not None and rec_p["comp"][k] == 16 and rec_i["comp"][j] == 16:
            matched_p.append(k)
            matched_i.append(j)
    if matched_p:
        dp = rec_p["delta"][matched_p]
        di = rec_i["delta"][matched_i]
        cross_combo["discMatched"] = {
            "records": int(len(matched_p)), "deltaPearson": pearson(dp, di),
            "mech1PointNet": float(np.sum(rec_p["mech1"][matched_p])),
            "mech1IntNet": float(np.sum(rec_i["mech1"][matched_i])),
            "signConcordanceFrac": float(np.mean(np.sign(dp) == np.sign(di))),
            "meanAbsDeltaDiff": float(np.mean(np.abs(dp - di)))}
    else:
        cross_combo["discMatched"] = {"records": 0, "deltaPearson": None,
                                      "signConcordanceFrac": None}

    per_combo_gates = {}
    for ckey, gi in guard_inputs.items():
        per_combo_gates[ckey] = guard_gates_for_combo(
            gi["panel_delta"], gi["panel_allsafe_delta"], gi["disc_delta"],
            gi["disc_allsafe_delta"], gi["disc_notallsafe_delta"], gi["disc_pos"],
            gi["disc_notallsafe_pos"], gi["disc_mech1"], gi["disc_harm_keys"],
            gi["panel_keys"])
        per_combo_gates[ckey]["inputs"] = gi

    sufficiency["fatalFailures"] = fatal
    enough = not fatal
    label, gates = decide_w90(enough, bool(fp_audit["ok"]), per_combo_gates)

    percomp_out = {}
    for ckey, comps in percomp_stored.items():
        percomp_out[ckey] = {}
        for cstr, e in sorted(comps.items(), key=lambda kv: int(kv[0])):
            percomp_out[ckey][cstr] = {"name": e["name"], "all": e["all"].summary(),
                                       "affected": e["affected"].summary()}
    receipt = {"schema": "w90_dev2_attribution_v1", "devRoot": str(dev_root),
               "freezeSha256": freeze_sha, "freezeFiles": len(freeze["files"]),
               "sufficiency": sufficiency, "conservation": conservation,
               "reproductionDEV2": reproduction, "reproductionW89": w89_repro,
               "populationsStored": populations, "perComponentStored": percomp_out,
               "attribution": tables, "dedup": dedup_tables,
               "crossCombo": cross_combo,
               "fpHistRetainedByPop": {f"{k[0]}|{k[1]}": v for k, v in sorted(fp_hist.items())},
               "fpHistRetainedByClass": {f"{k[0]}|{k[1]}": v for k, v in sorted(fp_hist_class.items())},
               "decisionGates": gates, "decision": label,
               "primarySlice": "bil/sine_point",
               "headlineClaimed": bool(enough),
               "elapsedSeconds": {"trim": trim_seconds, "main": main_seconds,
                                  "total": round(time.time() - t_start, 3)}}
    try:
        sha = write_strict_json_exclusive(out_path, receipt)
    except StrictJsonError as exc:
        print(f"ABORT receipt not strict JSON: {exc}")
        return 2
    print(f"[w90_analyze] decision={label} gates={gates} sha256={sha} "
          f"seconds={receipt['elapsedSeconds']}")
    return 0 if enough else 2


if __name__ == "__main__":
    raise SystemExit(main())
