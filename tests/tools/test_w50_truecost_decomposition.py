"""W50 unit tests: renderer identities, fabricated-surface diagnostic and
cross-scores, native parity on an identity fixture, summary/verdict logic
on fabricated paired records, assignments, and preregistration guards.
No diagnostic-cohort scoring; no retained/blind rows.
"""

import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import w50_truecost_decomposition as w50  # noqa: E402
import w46_warped_correspondence as w46  # noqa: E402
import w47_repeat_validity as w47  # noqa: E402
import w48_attribution as w48  # noqa: E402
import w49_area_filter as w49  # noqa: E402


# --- renderer -----------------------------------------------------------------

def _one_case(freq="fine"):
    assign = w50.fresh_assignments()[0]
    geo = w47._geometry(assign)
    w48.shift_phase([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], 0.50)
    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
    rng = np.random.default_rng(np.random.SeedSequence([50101, 0, 7]))
    fn = w48.make_fresh_texture("unique", freq, rng, geo["period"])
    return {"geo": geo, "texture_fn": fn}, geo


def test_integrated_s1_equals_point():
    case, geo = _one_case()
    pt = w50.render_plane_point(geo["tgt_cam"], case)
    s1 = w50.render_plane_integrated_full(geo["tgt_cam"], case, 1)
    assert float(np.max(np.abs(pt - s1))) < 1e-12


def test_integrated_roi_equals_full_on_roi():
    case, geo = _one_case()
    full = w50.render_plane_integrated_full(geo["tgt_cam"], case, 3)
    roi_img, _ = w50.render_plane_integrated(geo["tgt_cam"], case, geo["true_uv"], S=3)
    x0, x1, y0, y1 = w50.roi_box(geo["true_uv"], full.shape)
    assert float(np.max(np.abs(roi_img[y0:y1, x0:x1] - full[y0:y1, x0:x1]))) < 1e-12


def test_integrated_constant_texture_exact():
    case, geo = _one_case()
    case = dict(case)
    case["texture_fn"] = lambda p, q: np.full_like(np.asarray(p, dtype=float), 0.37)
    roi_img, rms = w50.render_plane_integrated(geo["tgt_cam"], case, geo["true_uv"], S=4)
    x0, x1, y0, y1 = w50.roi_box(geo["true_uv"], roi_img.shape)
    assert np.allclose(roi_img[y0:y1, x0:x1], 0.37)
    assert rms == pytest.approx(0.0, abs=1e-12)


def test_roi_bound_inside_half():
    b = w50._analytic_roi_bound()
    assert b["bound_inside_roi"] is True
    assert b["conservative_sample_bound_px"] < w50.ROI_HALF_PX


# --- fabricated surface diagnostic -------------------------------------------

def test_surface_diagnostic_true_rival_margin_bins():
    surf = w50._fake_surface()
    diag = w50.surface_diagnostic(surf, (51.4, 49.6), (57.4, 49.6))
    assert diag["cost_true"] == pytest.approx(0.20)
    assert diag["rival_int"] == [55, 50]
    assert diag["rival_cost"] == pytest.approx(0.25)
    assert diag["margin_true"] == pytest.approx(0.05)
    assert diag["rival_peak_bin"] == "near"      # dist 4 from true int
    assert diag["winner_peak_bin"] == "local"    # winner at true cell
    assert diag["supported_true"] is True and diag["margin_defined"] is True


def test_surface_diagnostic_outside_and_nonfinite():
    surf = w50._fake_surface()
    far = w50.surface_diagnostic(surf, (80.5, 49.6), (57.4, 49.6))
    assert far["cost_true"] is None and far["supported_true"] is False
    assert far["cost_true_reason"] == "outside_search"
    bad = w50._fake_surface()
    ms = np.asarray(bad["median_surface"]).copy()
    idx = w50._offset_index(np.asarray(bad["offsets"]))
    ms[idx[(1, 0)]] = np.nan
    bad["median_surface"] = ms
    diag = w50.surface_diagnostic(bad, (51.4, 49.6), (57.4, 49.6))
    assert diag["cost_true"] is None and diag["cost_true_reason"] == "nonfinite_at_cell"


def test_derive_paired_cross_scores():
    out = w50._analytic_surface_fixture()
    # B: true .20, rivalB .25 at (55,50); C: true .05, at rivalB .20
    assert out["paired_delta_true"] == pytest.approx(-0.15)
    assert out["paired_rival_b_in_candidate"] == pytest.approx(0.20)
    assert out["paired_delta_rival_cross_b"] == pytest.approx(-0.05)
    assert out["paired_delta_margin_cross_b"] == pytest.approx(0.10)


def test_scorers_take_no_truth_argument():
    # Truth-independence of the frozen scorers is structural: neither
    # forward surface signature accepts a true/heldout centre.
    for fn in (w46.forward_surface_warped, w49.forward_surface_area,
               w46.evaluate_pair_warped, w49.evaluate_pair_area):
        params = " ".join(inspect.signature(fn).parameters)
        assert "true" not in params and "heldout" not in params and "twin" not in params


# --- native parity on identity fixture ----------------------------------------

def test_native_parity_identity_fixture_both_methods():
    out = w50._analytic_parity_fixture()
    for method in ("baseline", "candidate"):
        assert out[method]["parity_status"] == "match", out[method]
        assert out[method]["credible"] is True, out[method]


# --- assignments ----------------------------------------------------------------

def test_assignments_deterministic_balanced_disjoint():
    a = w50.fresh_assignments(); b = w50.fresh_assignments()
    assert a == b and len(a) == 20
    assert sum(1 for x in a if x["angle_level"] == 0) == 10
    assert sum(1 for x in a if x["angle_level"] == 2) == 10
    counts = {i: sum(1 for x in a if x["brightness_index"] == i) for i in range(3)}
    assert counts == {0: 7, 1: 7, 2: 6}
    assert w50.SEED not in (47047, 48048, 49049)
    assert a != w49.stage_a_assignments()


# --- summary / verdict on fabricated paired records ------------------------------

def _fab_record(geom_id, renderer, delta_margin, delta_true=-0.10,
                cand_correct=False, base_correct=False, cand_category=None,
                base_category=None, texture_kind="unique", texture_freq="fine",
                phase="half", angle_label="high"):
    def down(cred_correct, category):
        cat = category or ("accepted_correct" if cred_correct else "uniqueness_rejection_correct_localised")
        return {"category": cat, "credible": bool(cred_correct),
                "credible_correct": bool(cred_correct),
                "accepted_wrong": bool(cat == "accepted_wrong"),
                "failure_category": "credible_match" if cred_correct else "ambiguous_uniqueness",
                "winner_localized": True, "at_twin": False, "dist_to_true_px": 0.5,
                "dist_to_twin_px": 6.0, "winner_subpixel": [50.0, 50.0],
                "gates": {}, "reciprocal_evaluated": bool(cred_correct),
                "reciprocal_ok": True if cred_correct else None,
                "recip_pass_fraction": 1.0 if cred_correct else None,
                "recip_n_pass": 3 if cred_correct else None,
                "recip_n_evaluated": 3 if cred_correct else None,
                "geometric_evaluated": bool(cred_correct), "best_cost_median": 0.2,
                "second_cost": 0.3, "uniqueness_margin": 0.1, "n_valid_templates": 3}

    def diag(cost_true, margin):
        return {"status": "ok", "centre_x": 50, "centre_y": 50, "cost_true": cost_true,
                "margin_true": margin, "supported_true": True, "margin_defined": True,
                "winner_peak_bin": "local", "rival_peak_bin": "near",
                "cost_at_twin": (cost_true + 0.4 if texture_kind == "unique" else cost_true + 0.01),
                "twin_minus_true_cost": 0.4 if texture_kind == "unique" else 0.01,
                "winner_int": [50, 50], "rival_int": [55, 50]}

    b_diag = diag(0.40, 0.05)
    c_diag = diag(0.40 + delta_true, 0.05 + delta_margin)
    paired = {"delta_true_cost_cand_minus_base": delta_true,
              "rival_b_cost_in_candidate": 0.45 + (delta_true + delta_margin),
              "rival_b_cost_in_candidate_reason": "ok",
              "rival_c_cost_in_baseline": 0.45, "rival_c_cost_in_baseline_reason": "ok",
              "delta_rival_cross_b": delta_true + delta_margin,
              "delta_rival_cross_c": delta_true + delta_margin,
              "delta_margin_own": delta_margin,
              "margin_at_rival_b_in_candidate": 0.05 + delta_margin,
              "delta_margin_cross_b": delta_margin,
              "margin_at_rival_c_in_baseline": 0.05,
              "delta_margin_cross_c": delta_margin,
              "twin_minus_true_base": b_diag["twin_minus_true_cost"],
              "twin_minus_true_cand": c_diag["twin_minus_true_cost"],
              "delta_twin_minus_true": 0.0, "winner_churn": False,
              "winner_c_at_rival_b": False, "winner_b_at_rival_c": False,
              "supported_both": True, "margin_defined_both": True,
              "cross_defined_both": True}
    entry = lambda d, down_: {"diag": d, "parity": {"status": "match", "mismatches": []},
                              "downstream": down_, "reverse_at_true": {"ok": True}}
    return {"geom_id": geom_id, "angle_level": 2 if angle_label == "high" else 0,
            "angle_label": angle_label, "angle_design_deg": 62.0 if angle_label == "high" else 12.0,
            "phase": phase, "texture_kind": texture_kind, "texture_freq": texture_freq,
            "renderer": renderer, "brightness_index": 0, "brightness_gain": 1.0,
            "brightness_offset": 0.0, "true_uv": [50.4, 49.6], "twin_uv": [56.4, 49.6],
            "renderer_roi_rms_diff_target": 0.0, "render_time_s": 0.01,
            "baseline": entry(b_diag, down(base_correct, base_category)),
            "candidate": entry(c_diag, down(cand_correct, cand_category)),
            "paired": paired}


def _primary_records(point_dm, int_dm, cand_correct=False):
    rows = []
    for gi in range(10, 20):
        rows.append(_fab_record(gi, "point", point_dm, cand_correct=cand_correct))
        rows.append(_fab_record(gi, "integrated", int_dm, cand_correct=cand_correct))
    return rows


def test_verdict_selective_recovers_and_translates():
    s = w50.summarise(_primary_records(0.06, 0.06, cand_correct=True))
    v = s["verdict"]
    assert v["selective_point"] and v["selective_integrated"] and v["selective_pooled"]
    assert v["headline"] == "SELECTIVE_TRUE_COST_RECOVERY"
    assert v["translates_to_accepted_correct_primary_pooled"] is True


def test_verdict_common_mode_when_rival_falls_with_true():
    s = w50.summarise(_primary_records(0.0, 0.0))
    v = s["verdict"]
    assert v["headline"] == "COMMON_MODE_COST_REDUCTION_NO_SELECTIVE_DISCRIMINATION", v


def test_verdict_acquisition_dependent():
    s = w50.summarise(_primary_records(0.0, 0.06))
    v = s["verdict"]
    assert v["acquisition_dependent"] is True
    assert v["headline"] == "ACQUISITION_DEPENDENT_SELECTIVE_EFFECT", v


def test_verdict_inconclusive_support_and_parity_precedence():
    s = w50.summarise(_primary_records(0.06, 0.06)[:4])
    assert s["verdict"]["headline"] == "INCONCLUSIVE_SUPPORT"
    rows = _primary_records(0.06, 0.06)
    rows[0]["candidate"]["parity"] = {"status": "mismatch", "mismatches": ["winner_int"]}
    s2 = w50.summarise(rows)
    assert s2["verdict"]["headline"] == "MEASUREMENT_INVALID_PARITY_MISMATCH"


def test_summary_transitions_and_reverse_limited_flag():
    rows = _primary_records(0.06, 0.06)
    for r in rows:
        r["candidate"]["downstream"] = dict(
            r["candidate"]["downstream"],
            category="reciprocal_rejection_correct_localised", credible=False,
            credible_correct=False)
    s = w50.summarise(rows)
    blk = s["transitions_primary_pooled_renderer"]["margin_improved_ge_gate_not_accepted_cand"]
    assert blk["n"] == 20
    assert blk["reciprocal_rejection_share_cand"] == pytest.approx(1.0)
    assert s["verdict"]["reverse_limited_primary"] is True


# --- guards ---------------------------------------------------------------------

def test_preregistration_hash_guard_and_no_overwrite(tmp_path):
    for rel in w50.CODE_FILES:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("placeholder\n", encoding="utf-8")
    orig = w50.REPO
    w50.REPO = tmp_path
    try:
        hashes = w50._code_sha256()
        w50._check_hashes(hashes)
        tampered = dict(hashes); k = next(iter(tampered)); tampered[k] = "0" * 64
        with pytest.raises(w50.W50Refusal):
            w50._check_hashes(tampered)
        out = tmp_path / "ev"; out.mkdir(parents=True)
        (out / "PREREGISTRATION.json").write_text(
            json.dumps({"code_sha256": hashes}), encoding="utf-8")
        w50.check_preregistration(out)
        with pytest.raises(w50.W50Refusal):
            w50.write_preregistration(out)
    finally:
        w50.REPO = orig


def test_planned_counts_consistent():
    c = w50._planned_counts()
    assert c["planned_paired_cases"] == 320
    assert c["primary_pooled_renderer_unique_fine_half_high"] == 20
    assert c["primary_point_unique_fine_half_high"] == 10
