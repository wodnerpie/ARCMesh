#!/usr/bin/env python3
"""W90 pure attribution helpers (reusable; evaluation only).

Frozen semantics: Docs/07_validation/w90_preregistration.md. Inputs are
already-fixed W89 policy masks/weights plus evaluation-only class and
footprint codes; nothing here reads DEV2 files, truth files, or labels
for any decision (there is no decision here beyond the preregistered
descriptive guard gates). Nothing here deletes any file.
"""
import hashlib

import numpy as np

CLASS_CLEAN = 0
CLASS_MISSING = 1
CLASS_FOREIGN = 2
CLASS_MIXED = 3
CLASS_UNKNOWN = 4

FP_NOTL0 = 0
FP_ACCEPT = 1

FP_CATEGORY_NAMES = ["allSafe", "someSafe", "noneSafe"]
# -1 = no retained views in the mask used for categorisation.

TERM_NAMES = ("selfF", "selfC", "selfO", "selfD",
              "crossFC", "crossFO", "crossCO", "crossFD", "crossCD", "crossOD")


def _ratio(num, den):
    if den is None or den == 0:
        return None
    return float(num / den)


def group_masks(retain, drop, class_code):
    """Partition contributors into F/C/O retained groups and D dropped.

    retain/drop/class_code share one (nviews, ntex) shape. Returns dict
    of boolean masks (F, C, O, D) that are pairwise disjoint with
    F|C|O == retain and D == drop (asserted by construction checks in
    the analyzer; here a ValueError is raised on class-code overflow).
    """
    retain = np.asarray(retain, dtype=bool)
    drop = np.asarray(drop, dtype=bool)
    cc = np.asarray(class_code)
    if retain.shape != drop.shape or retain.shape != cc.shape:
        raise ValueError("group mask arrays must share one shape")
    f_mask = retain & ((cc == CLASS_FOREIGN) | (cc == CLASS_MIXED))
    c_mask = retain & (cc == CLASS_CLEAN)
    o_mask = retain & ((cc == CLASS_MISSING) | (cc == CLASS_UNKNOWN))
    covered = f_mask | c_mask | o_mask
    if np.any(retain & ~covered):
        raise ValueError("retained view with class code outside 0..4")
    return {"F": f_mask, "C": c_mask, "O": o_mask, "D": drop.copy()}


def group_vectors(wn, errors, masks):
    """Baseline group error vectors g_G = sum wn*e over each group mask.

    wn (nviews, ntex), errors (nviews, ntex, 3), masks dict of bool
    (nviews, ntex). Returns dict G -> (ntex, 3) float64.
    """
    wn = np.asarray(wn, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    out = {}
    for name, mask in masks.items():
        w = np.where(np.asarray(mask, dtype=bool), wn, 0.0)
        out[name] = np.sum(w[:, :, None] * errors, axis=0)
    return out


def decompose_groups(gF, gC, gO, gD, affected, retained_sum):
    """Exact signed decomposition of grouped recon delta (mean RGB).

    lamR = 1/S on affected texels else 1; lamD = 0 on affected else 1.
    Returns dict of (ntex,) arrays: delta, mech1/mech2/mech3, the four
    self and six cross terms, plus cancellation descriptors
    cancelDR = (1/3)<gD, gR>, normD = (1/3)||gD||^2, normR = (1/3)||gR||^2.
    """
    affected = np.asarray(affected, dtype=bool)
    S = np.asarray(retained_sum, dtype=np.float64)
    lamR = np.where(affected, 1.0 / np.where(affected, S, 1.0), 1.0)
    lamD = np.where(affected, 0.0, 1.0)
    vecs = {"F": np.asarray(gF, dtype=np.float64), "C": np.asarray(gC, dtype=np.float64),
            "O": np.asarray(gO, dtype=np.float64), "D": np.asarray(gD, dtype=np.float64)}
    lam = {"F": lamR, "C": lamR, "O": lamR, "D": lamD}

    def self_term(g):
        return (lam[g] ** 2 - 1.0) * np.sum(vecs[g] ** 2, axis=-1) / 3.0

    def cross_term(g, h):
        return 2.0 * (lam[g] * lam[h] - 1.0) * np.sum(vecs[g] * vecs[h], axis=-1) / 3.0

    terms = {
        "selfF": self_term("F"), "selfC": self_term("C"),
        "selfO": self_term("O"), "selfD": self_term("D"),
        "crossFC": cross_term("F", "C"), "crossFO": cross_term("F", "O"),
        "crossCO": cross_term("C", "O"), "crossFD": cross_term("F", "D"),
        "crossCD": cross_term("C", "D"), "crossOD": cross_term("O", "D"),
    }
    terms["mech1"] = terms["selfF"] + terms["crossFC"] + terms["crossFO"]
    terms["mech2"] = terms["selfD"] + terms["crossFD"] + terms["crossCD"] + terms["crossOD"]
    terms["mech3"] = terms["selfC"] + terms["selfO"] + terms["crossCO"]
    terms["delta"] = terms["mech1"] + terms["mech2"] + terms["mech3"]
    gR = vecs["F"] + vecs["C"] + vecs["O"]
    terms["cancelDR"] = np.sum(vecs["D"] * gR, axis=-1) / 3.0
    terms["normD"] = np.sum(vecs["D"] ** 2, axis=-1) / 3.0
    terms["normR"] = np.sum(gR ** 2, axis=-1) / 3.0
    terms["lamR"] = lamR
    return terms


def fp_categories(mask, fpcat):
    """0=allSafe, 1=someSafe, 2=noneSafe, -1=no views in mask (per texel).

    mask/fpcat share (nviews, ntex). fp-safe means fpcat == 1 exactly.
    Pure function of mask/fpcat only (no labels, no truth).
    """
    mask = np.asarray(mask, dtype=bool)
    fp = np.asarray(fpcat)
    if mask.shape != fp.shape:
        raise ValueError("fp category arrays must share one shape")
    n_in = np.sum(mask, axis=0)
    n_safe = np.sum(mask & (fp == FP_ACCEPT), axis=0)
    cat = np.full(mask.shape[1], -1, dtype=np.int64)
    cat[n_in > 0] = 2
    cat[(n_in > 0) & (n_safe == n_in)] = 0
    cat[(n_in > 0) & (n_safe > 0) & (n_safe < n_in)] = 1
    return cat


def positive_negative_sums(values):
    """(pos_mass, neg_mass_signed, net, n_pos, n_neg) for a 1-D array."""
    v = np.asarray(values, dtype=np.float64)
    pos = float(np.sum(v[v > 0])) if v.size else 0.0
    neg = float(np.sum(v[v < 0])) if v.size else 0.0
    return {"pos": pos, "neg": neg, "net": float(pos + neg),
            "nPos": int(np.count_nonzero(v > 0)), "nNeg": int(np.count_nonzero(v < 0))}


def concentration_shares(values, cutpoints=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
                         frac_points=(0.01, 0.05, 0.10)):
    """Top-mass shares of the positive (harm) and negative (benefit) parts.

    Returns dict with totalPos/totalNeg magnitudes and cumulative shares
    at absolute cutpoints plus fractional (of nonzero-count) points.
    Shares are None when the corresponding total mass is 0.
    """
    v = np.asarray(values, dtype=np.float64)
    out = {}
    for label, part in (("pos", v[v > 0]), ("negMag", -v[v < 0])):
        total = float(np.sum(part)) if part.size else 0.0
        srt = np.sort(part)[::-1] if part.size else part
        cum = np.cumsum(srt) if part.size else srt
        entry = {"totalMass": total, "count": int(part.size), "byCount": {}, "byFrac": {}}
        for k in cutpoints:
            if total > 0 and part.size:
                entry["byCount"][str(k)] = float(cum[min(k, part.size) - 1] / total)
            else:
                entry["byCount"][str(k)] = None
        for f in frac_points:
            key = str(f)
            if total > 0 and part.size:
                kk = max(1, int(np.ceil(f * part.size)))
                entry["byFrac"][key] = float(cum[min(kk, part.size) - 1] / total)
            else:
                entry["byFrac"][key] = None
        out[label] = entry
    return out


def pearson(x, y):
    """Pearson correlation of two equal-length arrays (None if degenerate)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size or x.size < 2:
        return None
    xd = x - float(np.mean(x))
    yd = y - float(np.mean(y))
    den = float(np.sqrt(np.sum(xd ** 2) * np.sum(yd ** 2)))
    if den == 0.0:
        return None
    return float(np.sum(xd * yd) / den)


def exact_world_key(world_row, component):
    """Exact dedup key: float64 world bytes (+0.0 normalisation) + component."""
    w = np.asarray(world_row, dtype=np.float64).ravel() + 0.0
    return (w.tobytes(), int(component))


def rounded_world_key(world_row, component, decimals=9):
    """Rounded-9 dedup key: numpy round at 9 decimals, -0.0 normalised."""
    w = np.round(np.asarray(world_row, dtype=np.float64).ravel(), decimals) + 0.0
    return (w.tobytes(), int(component))


def group_indices_by_key(keys):
    """Dict key -> list of record indices (first-occurrence order kept)."""
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    return groups


def representative_indices(keys):
    """Earliest record index per key, in first-occurrence key order."""
    seen = {}
    reps = []
    for i, k in enumerate(keys):
        if k not in seen:
            seen[k] = i
            reps.append(i)
    return reps


def evidence_signature(valid, level, rcat, stage, fpcat, class_code, wn, chosen_col):
    """SHA-256 hex over one texel's per-view evidence bytes (all views)."""
    h = hashlib.sha256()
    for arr in (np.asarray(valid), np.asarray(level), np.asarray(rcat),
                np.asarray(stage), np.asarray(fpcat), np.asarray(class_code)):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(np.ascontiguousarray(np.asarray(wn, dtype=np.float64)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(chosen_col, dtype=np.float64)).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- fp audit

# Tokens that must not appear in the footprintCategory body (geometry-only
# function): winner/component oracles, diag records, truth fields and any
# colour-valued read. Depth validity/depth>0 and dimensions are allowed.
_FP_BODY_FORBIDDEN = (
    "triangleIdMap", "diagWinners", "diagUV", "diagValid", "component",
    "Component", "truth", "Truth", "field_rgb", "sourceFrames",
    "winner", "Winner", "class_code", "acceptedCross",
)

_FP_BUILDER_FORBIDDEN = (
    "triangleIdMap", "diagWinners", "diagUV", "component", "Component",
    "truth", "field_rgb", "sourceFrames",
)

_FP_CALLER_NEEDLES = (
    "const FpCat fpCat = footprintCategory(",
    "projected.u, projected.v, view.depthMap",
    "rep.viewFpCat[vi * count + t] = static_cast<std::uint8_t>(fpCat);",
    "_viewfpcat.u8",
)


def _region(text, start_marker, end_marker=None):
    i = text.find(start_marker)
    if i < 0:
        return None
    if end_marker is None:
        return text[i:]
    j = text.find(end_marker, i)
    if j < 0:
        return text[i:]
    return text[i:j]


def audit_fp_source(text):
    """Mechanical geometry-only audit of frozen w87_probe.cpp text.

    Region A: footprintCategory definition body (signature to its closing
    brace followed by a blank line). Region B: builders segment from the
    first buildFootprintEdges occurrence to the category signature.
    Region C: caller/storage substrings anywhere in the file. Returns
    dict with ok flag and per-check detail; missing markers fail closed.
    """
    checks = []

    def record(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # Region A: from the category signature to the function-closing brace.
    sig = "FpCat footprintCategory("
    i = text.find(sig)
    body = None
    if i >= 0:
        j = text.find("\n}\n", i)
        body = text[i:j] if j >= 0 else text[i:]
    record("category_body_found", body is not None and len(body) > 200,
           f"bodyChars={0 if body is None else len(body)}")
    if body is not None:
        hits = [tok for tok in _FP_BODY_FORBIDDEN if tok in body]
        record("category_body_no_oracle_tokens", not hits, f"hits={hits}")
        for needle, nm in ((("FpCat::Accept",), "accept_token"),
                           (("entry.valid",), "depth_valid_read"),
                           (("tapDepth > 0.0",), "depth_positive_read"),
                           (("segmentIntersectsRect",), "barrier_test")):
            record(f"category_body_{nm}", all(s in body for s in needle), "")
    else:
        record("category_body_no_oracle_tokens", False, "body missing")

    # Region B: builders from first buildFootprintEdges to the category sig.
    builders = None
    bi = text.find("buildFootprintEdges(")
    if bi >= 0 and i > bi:
        builders = text[bi:i]
    record("builders_region_found", builders is not None and len(builders) > 1000,
           f"chars={0 if builders is None else len(builders)}")
    if builders is not None:
        hits = [tok for tok in _FP_BUILDER_FORBIDDEN if tok in builders]
        record("builders_no_oracle_tokens", not hits, f"hits={hits}")
        for needle, nm in (("buildFootprintContext(", "context_builder"),
                           ("mesh.vertices", "mesh_vertices"),
                           ("mesh.triangles", "mesh_triangles")):
            record(f"builders_{nm}", needle in builders, "")
    else:
        record("builders_no_oracle_tokens", False, "region missing")

    # Region C: caller + storage needles.
    missing = [n for n in _FP_CALLER_NEEDLES if n not in text]
    record("caller_and_storage_present", not missing, f"missing={missing}")
    record("accept_is_code1", "Accept = 1," in text, "")

    ok = bool(checks) and all(c["ok"] for c in checks)
    return {"ok": ok, "checks": checks}


def guard_gates_for_combo(panel_delta_net, panel_allsafe_delta,
                          disc_delta_net, disc_allsafe_delta,
                          disc_notallsafe_delta, disc_pos_harm,
                          disc_notallsafe_pos_harm, disc_mech1_net,
                          disc_harm_keys, panel_affected_keys):
    """Preregistered per-combo guard gates (W90 preregistration)."""
    panel_headroom = bool(panel_delta_net < 0 and panel_allsafe_delta < 0
                          and panel_allsafe_delta <= 0.5 * panel_delta_net)
    disc_flagged = bool(disc_delta_net > 0 and disc_allsafe_delta <= 0
                        and disc_notallsafe_delta > 0
                        and disc_pos_harm > 0
                        and disc_notallsafe_pos_harm >= 0.5 * disc_pos_harm)
    mech_majority = bool(disc_delta_net > 0 and disc_mech1_net >= 0.5 * disc_delta_net)
    dedup_enough = bool(disc_harm_keys >= 30 and panel_affected_keys >= 30)
    return {"panelHeadroom": panel_headroom, "discFlagged": disc_flagged,
            "mechForeignMajority": mech_majority, "dedupEnough": dedup_enough,
            "panelBenefitShareAllSafe": _ratio(panel_allsafe_delta, panel_delta_net),
            "discHarmShareFlagged": _ratio(disc_notallsafe_pos_harm, disc_pos_harm),
            "discMech1ShareOfNet": _ratio(disc_mech1_net, disc_delta_net)}


def decide_w90(sufficient, fp_audit_ok, per_combo_gates):
    """W90 descriptive label. per_combo_gates: {combo: gate-dict}.

    All four numeric gates must pass in every combo present, plus the
    fp audit. Missing combos or missing gates fail closed to PARK
    (when sufficient) rather than raising.
    """
    gate_names = ("panelHeadroom", "discFlagged", "mechForeignMajority", "dedupEnough")
    combos = sorted(per_combo_gates.keys()) if isinstance(per_combo_gates, dict) else []
    both_ok = bool(combos) and all(
        isinstance(per_combo_gates.get(c), dict)
        and all(bool(per_combo_gates[c].get(g)) for g in gate_names)
        for c in combos)
    gates = {"sufficient": bool(sufficient), "fpAuditOk": bool(fp_audit_ok),
             "allNumericGatesBothCombos": both_ok, "combos": combos,
             "perCombo": per_combo_gates}
    if not sufficient:
        return "W90_RECORDS_INSUFFICIENT", gates
    if both_ok and fp_audit_ok:
        return "W90_GUARD_JUSTIFIED", gates
    return "W90_PARK_SELECTION", gates
