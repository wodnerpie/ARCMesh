#!/usr/bin/env python3
"""W89 counterfactual blend policy (pure, reusable; evaluation only).

Frozen semantics: Docs/07_validation/w89_preregistration.md. After
normal production disagreement/cap (stored stages), iff another
already-accepted fully depth-supported active level-0 view exists at
a texel, drop accepted partial-depth level-0 views (anchor included)
and renormalize the remaining actual positive weights; otherwise
reproduce the stored weights exactly.

The decision reads ONLY valid/level/rcat/stage/wn. Component labels,
diag winners, masks, FP categories, truth and errors are never read
here; the reporting helpers below consume evaluation-only class codes
after the weights are fixed. Nothing here deletes any file.
"""
import numpy as np

RCAT_NOTL0 = 0
RCAT_PARTIAL = 1
RCAT_ALL_VALID = 2
RCAT_ZERO_SUPPORT = 3
RCAT_MISSING_DEPTH = 4
RCAT_DIM_MISMATCH = 5
RCAT_BAD_INPUT = 6

CLASS_CLEAN = 0
CLASS_MISSING = 1
CLASS_FOREIGN = 2
CLASS_MIXED = 3
CLASS_UNKNOWN = 4
CLASS_NAMES = ["clean", "missing", "foreign", "mixed", "unknown"]

STAGE_NONE = 0
STAGE_ANCHOR = 1
STAGE_CONTRIBUTOR = 2
STAGE_DISAGREEMENT = 3
STAGE_CAP_DROPPED = 4

COMPONENT_RATIO_MAX = 1.05
COMPONENT_MIN_AFFECTED = 30


def _ratio(num, den):
    if den is None or den == 0:
        return None
    return float(num / den)


def counterfactual_weights(valid, level, rcat, stage, wn):
    """Counterfactual weights for stored bil candidates (nviews, ntex).

    Returns dict with wcf (float64), contrib/triggerClean/partialAcc/
    drop/retain boolean (nviews, ntex) masks, hasTrigger (ntex,),
    retainedSum S (ntex,), droppedMass (ntex,) and nDrop (ntex,).
    Texels with no drop keep the stored wn values exactly (copy).
    """
    valid = np.asarray(valid, dtype=bool)
    level = np.asarray(level)
    rcat = np.asarray(rcat)
    stage = np.asarray(stage)
    wn = np.asarray(wn, dtype=np.float64)
    if valid.ndim != 2 or not (level.shape == rcat.shape == stage.shape
                               == wn.shape == valid.shape):
        raise ValueError("decision arrays must share one (nviews, ntex) shape")
    finite = np.isfinite(wn)
    contrib = valid & ((stage == STAGE_ANCHOR) | (stage == STAGE_CONTRIBUTOR)) \
        & finite & (wn > 0)
    trigger_clean = contrib & (level == 0) & (rcat == RCAT_ALL_VALID)
    partial_acc = contrib & (level == 0) & (rcat == RCAT_PARTIAL)
    has_trigger = np.any(trigger_clean, axis=0)
    drop = partial_acc & has_trigger[None, :]
    retain = contrib & ~drop
    retained_sum = np.sum(np.where(retain, wn, 0.0), axis=0)
    dropped_mass = np.sum(np.where(drop, wn, 0.0), axis=0)
    affected = np.any(drop, axis=0)
    if np.any(affected & ~(retained_sum > 0)):
        raise ValueError("affected texel without positive retained mass")
    wcf = wn.copy()
    if np.any(affected):
        safe_s = np.where(affected, retained_sum, 1.0)
        new_w = np.where(retain, wn / safe_s[None, :], 0.0)
        wcf[:, affected] = new_w[:, affected]
    return {"wcf": wcf, "contrib": contrib, "triggerClean": trigger_clean,
            "partialAcc": partial_acc, "drop": drop, "retain": retain,
            "hasTrigger": has_trigger, "retainedSum": retained_sum,
            "droppedMass": dropped_mass, "affected": affected,
            "nDrop": np.sum(drop, axis=0).astype(np.int64)}


def blend_colors(weights, chosen):
    """sum_v w * chosen in view-index order; chosen (nviews, ntex, 3)."""
    weights = np.asarray(weights, dtype=np.float64)
    chosen = np.asarray(chosen, dtype=np.float64)
    return np.sum(weights[:, :, None] * chosen, axis=0)


def texel_errors(blend, truth):
    """Per-texel mean-over-RGB MSE and MAE of blend vs truth (ntex, 3)."""
    diff = np.asarray(blend, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    mse = np.mean(diff ** 2, axis=-1)
    mae = np.mean(np.abs(diff), axis=-1)
    return mse, mae


def population_summary(mask, mse_base, mse_cf, mae_base, mae_cf,
                       gross_base_tex, gross_cf_tex):
    """Summed blend metrics over a texel mask (None-safe ratios)."""
    m = np.asarray(mask, dtype=bool)
    nb = float(np.sum(mse_base[m])) if np.any(m) else 0.0
    nc = float(np.sum(mse_cf[m])) if np.any(m) else 0.0
    mb = float(np.sum(mae_base[m])) if np.any(m) else 0.0
    mc = float(np.sum(mae_cf[m])) if np.any(m) else 0.0
    gb = float(np.sum(gross_base_tex[m])) if np.any(m) else 0.0
    gc = float(np.sum(gross_cf_tex[m])) if np.any(m) else 0.0
    return {"texels": int(np.count_nonzero(m)),
            "netBase": nb, "netCF": nc, "netRatio": _ratio(nc, nb),
            "netDelta": nc - nb,
            "maeBase": mb, "maeCF": mc, "maeRatio": _ratio(mc, mb),
            "maeDelta": mc - mb,
            "grossBase": gb, "grossCF": gc, "grossRatio": _ratio(gc, gb),
            "cancelBase": _ratio(nb, gb), "cancelCF": _ratio(nc, gc)}


def evaluation_only_splits(policy, stage, class_code, wn):
    """Per-texel evaluation-only flags (never used by the policy).

    False-clean definite: retained rcat-2 (triggerClean) view with
    component class foreign/mixed that gains weight (wcf > wn).
    Unknown-class retained trigger views bound the possible share.
    """
    wcf = policy["wcf"]
    wn = np.asarray(wn, dtype=np.float64)
    affected = policy["affected"]
    retain = policy["retain"]
    trigger = policy["triggerClean"]
    gained = retain & (wcf > wn)
    false_clean = gained & trigger & ((class_code == CLASS_FOREIGN)
                                      | (class_code == CLASS_MIXED))
    unknown_up = gained & trigger & (class_code == CLASS_UNKNOWN)
    clean_up = gained & trigger & (class_code == CLASS_CLEAN)
    shift = np.where(gained, wcf - wn, 0.0)
    anchor = np.asarray(stage) == STAGE_ANCHOR
    return {
        "hasFalseClean": np.any(false_clean, axis=0),
        "hasUnknownTrigger": np.any(unknown_up, axis=0),
        "hasCleanTrigger": np.any(clean_up, axis=0),
        "shiftFalseCleanMass": np.sum(np.where(false_clean, shift, 0.0), axis=0),
        "shiftUnknownMass": np.sum(np.where(unknown_up, shift, 0.0), axis=0),
        "shiftCleanMass": np.sum(np.where(clean_up, shift, 0.0), axis=0),
        "anchorDropped": np.any(policy["drop"] & anchor, axis=0),
        "anchorCleanRetained": np.any(retain & trigger & anchor, axis=0),
        "contribPartialDropped": np.any(
            policy["drop"] & (np.asarray(stage) == STAGE_CONTRIBUTOR), axis=0),
        "nFalseCleanViews": np.sum(false_clean, axis=0).astype(np.int64),
        "nUnknownTriggerViews": np.sum(unknown_up, axis=0).astype(np.int64),
        "_affected": affected,
    }


def decide_label(sufficient, r_panel_all, r_panel_trim, r_panel_aff,
                 r_false_clean, component_aff):
    """W89 descriptive decision (preregistered; cannot overturn priors).

    sufficient: bool (no fatal sufficiency failure).
    r_*: net ratios on the primary slice (None = undefined/empty).
    component_aff: {component: (ratio_or_None, affected_count)} for
    sine_point ALLCOMP AFFECTED sets. Returns (label, gates dict).
    """
    def _lt1(r):
        return bool(r is not None and r < 1.0)

    benefit = bool(_lt1(r_panel_all) and _lt1(r_panel_trim) and _lt1(r_panel_aff))
    foreign_harm = bool(r_false_clean is not None and r_false_clean > 1.0)
    harm_components = sorted(
        c for c, (ratio, n_aff) in component_aff.items()
        if ratio is not None and n_aff >= COMPONENT_MIN_AFFECTED
        and ratio > COMPONENT_RATIO_MAX)
    component_harm = bool(harm_components)
    gates = {"sufficient": bool(sufficient), "panelBenefit": benefit,
             "foreignHarm": foreign_harm, "componentHarm": component_harm,
             "harmComponents": harm_components,
             "rPanelAll": r_panel_all, "rPanelTrim": r_panel_trim,
             "rPanelAff": r_panel_aff, "rFalseClean": r_false_clean}
    if not sufficient:
        return "RECORDS_INSUFFICIENT", gates
    if benefit and not foreign_harm and not component_harm:
        return "W89_WARRANT_FRESH_NATIVE", gates
    if benefit:
        return "W89_BENEFIT_WITH_FOREIGN_HARM", gates
    return "W89_NO_PANEL_BENEFIT", gates
