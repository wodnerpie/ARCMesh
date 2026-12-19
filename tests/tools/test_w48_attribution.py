"""W48 unit tests: taxonomy, statistics helpers, photo/plane interventions,
determinism and fail-closed guards.  Fabricated records only — these tests
never read retained evidence outcomes."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import w48_attribution as w48  # noqa: E402


def _rec(fc, credible=False, **kw):
    r = {"failure_category": fc, "credible": credible,
         "gates": kw.pop("gates", {}), "uniqueness_margin": 0.01,
         "best_cost_median": 0.3, "second_cost": 0.31}
    r.update(kw)
    return r


# --- taxonomy: correct-localised vs wrong-winner, order-aware -------------

def test_credible_localised_is_accepted_correct():
    out = w48.classify_failure(_rec("credible_match", credible=True), True)
    assert out["category"] == "accepted_correct"


def test_credible_not_localised_is_accepted_wrong():
    out = w48.classify_failure(_rec("credible_match", credible=True), False)
    assert out["category"] == "accepted_wrong"


def test_uniqueness_split_by_winner_localisation():
    assert w48.classify_failure(_rec("ambiguous_uniqueness"), True)["category"] == \
        "uniqueness_rejection_correct_localised"
    assert w48.classify_failure(_rec("ambiguous_uniqueness"), False)["category"] == \
        "uniqueness_rejection_wrong_winner"


def test_reciprocal_split_and_non_evaluated_flag():
    out = w48.classify_failure(_rec("reciprocal_asymmetric"), True)
    assert out["category"] == "reciprocal_rejection_correct_localised"
    assert out["reciprocal_evaluated"] is False  # absent means short-circuit
    out2 = w48.classify_failure(
        _rec("reciprocal_asymmetric", reciprocal={"ok": False}), False)
    assert out2["category"] == "reciprocal_rejection_wrong_winner"
    assert out2["reciprocal_evaluated"] is True


def test_cost_vs_agree_split_uses_gates():
    cost = w48.classify_failure(
        _rec("descriptor_failure_cost", gates={"cost_ok": False, "agree_ok": False}), True)
    agree = w48.classify_failure(
        _rec("descriptor_failure_cost", gates={"cost_ok": True, "agree_ok": False}), True)
    assert cost["category"] == "cost_rejection"
    assert agree["category"] == "agree_rejection"


def test_winner_localised_from_distance():
    rec = _rec("ambiguous_uniqueness", best_centre_subpixel=[10.5, 20.4])
    assert w48.winner_localized(rec, heldout_uv=[11.0, 20.0]) is True
    assert w48.winner_localized(rec, heldout_uv=[40.0, 20.0]) is False
    assert w48.winner_localized(_rec("ambiguous_uniqueness")) is None


# --- numeric helpers -------------------------------------------------------

def test_phase_error_extremes():
    assert w48.phase_error([10.0, 20.0]) == pytest.approx(0.0)
    assert w48.phase_error([10.5, 20.5]) == pytest.approx(0.5)
    assert w48.phase_error([10.25, 20.75]) == pytest.approx(0.25)
    assert w48.phase_error(None) is None


def test_wilson_bounds():
    ci = w48.wilson_ci(50, 100)
    assert ci["fraction"] == pytest.approx(0.5)
    assert ci["ci95"][0] < 0.5 < ci["ci95"][1]
    assert w48.wilson_ci(0, 0)["fraction"] is None


def test_spearman_monotonic():
    assert w48.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert w48.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_bin_label_missing_and_edges():
    bins = ((0.0, 20.0), (20.0, math.inf))
    assert w48._bin_label(None, bins) == "missing"
    assert w48._bin_label(20.0, bins) == "1"


# --- interventions ----------------------------------------------------------

def test_photo_transforms():
    flat = np.full((6, 6), 0.5)
    assert np.allclose(w48.photo_transform(flat, "identity"), flat)
    assert np.allclose(w48.photo_transform(flat, "blur"), flat)  # flat stays flat
    aff = w48.photo_transform(flat, "affine")
    assert aff[0, 0] == pytest.approx(0.625)
    gam = w48.photo_transform(np.array([[0.5]]), "gamma")
    assert gam[0, 0] == pytest.approx(0.5 ** 1.8)
    with pytest.raises(ValueError):
        w48.photo_transform(flat, "nope")


def test_perturbed_normal_angle():
    n = np.array([0.0, 0.0, 1.0]); d = np.array([1.0, 0.0, 0.0])
    p = w48.perturbed_normal(n, d, deg=4.0)
    ang = math.degrees(math.acos(float(np.clip(p @ n, -1, 1))))
    assert ang == pytest.approx(4.0)
    assert np.linalg.norm(p) == pytest.approx(1.0)


def test_shift_phase_sets_fraction():
    cams = [{"params9": [100.0, 100.0, 50.0, 50.0, 0, 0, 0, 0, 0]}]
    w48.shift_phase(cams, (70.2, 71.8), 0.5)
    assert cams[0]["params9"][2] == pytest.approx(50.3)
    assert cams[0]["params9"][3] == pytest.approx(49.7)


# --- determinism / guards ----------------------------------------------------

def test_fresh_assignments_deterministic():
    a = w48.fresh_assignments(); b = w48.fresh_assignments()
    assert a == b
    assert len(a) == w48.N_GEOMS
    assert {x["angle_level"] for x in a} == set(w48.ANGLE_LEVELS)


def test_retained_allowlist_refuses_blind(tmp_path):
    blind = w48.W47_ROOT / "pairs.jsonl"
    with pytest.raises(w48.W48Refusal):
        w48.assert_retained_path(blind)
    with pytest.raises(w48.W48Refusal):
        w48.assert_retained_path(tmp_path / "controls_pairs.jsonl")


def test_preregistration_hash_guard(tmp_path):
    for rel in w48.CODE_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("placeholder\n", encoding="utf-8")
    # monkeypatch REPO for the guard only
    orig = w48.REPO
    w48.REPO = tmp_path
    try:
        hashes = w48._code_sha256()
        w48._check_hashes(hashes)  # passes on matching placeholders
        tampered = dict(hashes)
        k = next(iter(tampered)); tampered[k] = "0" * 64
        with pytest.raises(w48.W48Refusal):
            w48._check_hashes(tampered)
        out = tmp_path / "ev"
        out.mkdir()
        (out / "PREREGISTRATION.json").write_text(
            json.dumps({"code_sha256": hashes}), encoding="utf-8")
        w48.check_preregistration(out)
        with pytest.raises(w48.W48Refusal):
            w48.write_preregistration(out)  # never overwrite a freeze
    finally:
        w48.REPO = orig


# --- regression: actual producer summaries -> verdicts -> report ----------
# The frozen W48 report mode crashed with KeyError because summarise_probes
# emits "half_minus_int_phase_unique_fine" while hypothesis_verdicts and
# build_report read "half_minus_int_phase_fine".  These tests drive the real
# producer functions (summarise_probes / analyse_w46 / analyse_w47) on
# fabricated minimal records and consume their outputs through the real
# verdict/report path, pinning every producer->consumer key surface.

def _fab_probe_records():
    rows = []
    for angle_level in (0, 2):
        for geom in (0, 1):
            for tex_kind in ("unique", "periodic"):
                photos = w48.PHOTO_UNIQUE if tex_kind == "unique" else w48.PHOTO_PERIODIC
                for freq in ("smooth", "fine"):
                    for phase in ("int", "half"):
                        for plane in ("exact", "perturbed"):
                            for photo in photos:
                                ok = (tex_kind == "unique" and freq == "smooth"
                                      and phase == "int" and plane == "exact"
                                      and photo == "identity")
                                rows.append({
                                    "geom_id": angle_level * 10 + geom,
                                    "angle_level": angle_level,
                                    "texture_kind": tex_kind, "texture_freq": freq,
                                    "phase": phase, "plane": plane, "photo": photo,
                                    "category": ("accepted_correct" if ok else
                                                 "uniqueness_rejection_wrong_winner"),
                                    "winner_localized": ok,
                                    "credible": ok, "at_twin": False,
                                    "twin_minus_true_cost": 0.5 if ok else -0.001,
                                    "footprint_plane_err_rms_px": 0.0 if plane == "exact" else 0.06,
                                })
    return rows


def _fab_w46_rows():
    wd = {"angle_median_deg": 30.0, "angle_max_deg": 35.0, "warp_dev_max_px": 1.0,
          "warp_dev_rms_px": 0.5, "scale_sv_min_median": 0.9, "scale_sv_max_median": 1.0,
          "mapped_centre_offset_median_px": 0.2}
    diag = {"rms_to_plane": 0.002, "extent_mid": 0.1, "extent_max": 0.2,
            "eigenvalues": [1e-6, 0.01, 0.04], "n_neighbours": 16}
    base = {"kind": "positive_loo", "point_id": 1, "target_view": 5,
            "heldout_uv": [10.0, 20.0], "best_centre_subpixel": [10.2, 20.1],
            "loc_dist_px": 0.22, "localized": True, "warp_diagnostics": dict(wd),
            "plane": {"normal": [0.0, 0.0, 1.0], "diag": dict(diag)},
            "pred_minus_heldout": [0.1, 0.1], "n_valid_templates": 3,
            "best_cost_median": 0.2, "second_cost": 0.5, "uniqueness_margin": 0.3,
            "gates": {"cost_ok": True, "agree_ok": True}}
    r1 = dict(base, credible=True, failure_category="credible_match")
    r2 = dict(base, point_id=2, credible=False, failure_category="ambiguous_uniqueness",
              uniqueness_margin=0.02, second_cost=0.22,
              warp_diagnostics=dict(wd, angle_median_deg=30.0),
              plane={"normal": [0.0, 0.0, 1.0], "diag": dict(diag, rms_to_plane=0.001)})
    r3 = dict(base, point_id=3, credible=False, failure_category="reciprocal_asymmetric",
              warp_diagnostics=dict(wd, angle_median_deg=70.0),
              plane={"normal": [0.0, 0.0, 1.0], "diag": dict(diag, rms_to_plane=0.003)},
              reciprocal={"pass_fraction": 0.5, "n_pass": 1, "n_evaluated": 2, "ok": False})
    return [r1, r2, r3]


def _fab_w47_rows():
    return [{"kind": "unique", "case_index": 0,
             "params": {"angle_level": 0, "target_offset_deg_design": 12.0,
                        "distortion": False, "phase_index": 0,
                        "brightness_index": 0, "direction_index": 0},
             "warp_diagnostics": {"angle_median_deg": 15.0, "warp_dev_max_px": 0.4,
                                  "scale_sv_min_median": 0.9, "scale_sv_max_median": 1.0},
             "surface_costs": {"twin_minus_true_cost": 0.8},
             "classification": {"outcome": "credible_true", "localized_true": True,
                                "dist_to_true_px": 0.1, "dist_to_twin_px": 6.0},
             "matcher": {"failure_category": "credible_match", "credible": True,
                         "gates": {}, "uniqueness_margin": 0.3,
                         "best_cost_median": 0.1, "second_cost": 0.4,
                         "best_centre_subpixel": [50.0, 50.0]}}]


def _fab_summaries():
    records = _fab_probe_records()
    probes_summary = {"n_records": len(records), "timings_s": {"total_s": 0.0},
                      "summary": w48.summarise_probes(records)}
    retained = {"w46": w48.analyse_w46(_fab_w46_rows()),
                "w47": w48.analyse_w47(_fab_w47_rows())}
    analytic = {"results": {
        "identity_displacement_max_err_px": 0.0,
        "baseline_unique": {"category": "accepted_correct"},
        "flat_target": {"category": "other_flat_no_support"},
        "shuffled_wrong_templates": {"category": "reciprocal_rejection_wrong_winner"},
        "axis_aligned_plant_w46_style": {"category": "accepted_correct"},
        "axis_aligned_plant_note": "fab"}}
    return retained, probes_summary, analytic


def test_summary_verdict_report_path():
    retained, probes_summary, analytic = _fab_summaries()
    summary = probes_summary["summary"]
    # producer emits the canonical paired key
    assert "half_minus_int_phase_unique_fine" in summary["paired"]
    verdicts = w48.hypothesis_verdicts(retained, probes_summary, analytic)
    for hyp in ("H1_sampling_aliasing", "H2_plane_error", "H3_photometric",
                "H4_correct_localised_uniqueness", "H5_reciprocal_at_correct_winner",
                "H6_confounding"):
        assert hyp in verdicts
    assert verdicts["H1_sampling_aliasing"]["half_minus_int_phase_fine_pp"] is not None
    report = w48.build_report(retained, probes_summary, analytic, verdicts)
    assert "Half-minus-integer phase (unique fine):" in report
    assert "Hypothesis verdicts (frozen rules in PREREGISTRATION.json)" in report


def test_other_modes_key_compatibility():
    retained, probes_summary, analytic = _fab_summaries()
    w46r = retained["w46"]
    for key in ("share_correct_localised", "n", "margin_median_correct_localised"):
        assert key in w46r["uniqueness_rejections"]
    for key in ("share_correct_localised", "n", "pass_fraction_median_correct_localised",
                "n_pass_median_correct_localised"):
        assert key in w46r["reciprocal_rejections"]
    for label in ("1", "3"):
        assert "fraction" in w46r["strata"]["by_angle_median"][label]["accepted_correct"]
    assert "sv>=0.8" in w46r["angle_by_svmin_cross"]
    assert "unique" in retained["w47"]["by_kind"]
    for key in ("identity_displacement_max_err_px", "baseline_unique", "flat_target",
                "shuffled_wrong_templates", "axis_aligned_plant_w46_style"):
        assert key in analytic["results"]
    for key in ("baseline_cells_exact_identity", "periodic_baseline_categories",
                "periodic_baseline_at_twin_credible", "periodic_baseline_n",
                "periodic_perturbed_categories", "periodic_perturbed_at_twin_credible",
                "periodic_perturbed_credible_true", "footprint_err_perturbed_median",
                "twin_minus_true_cost_median_periodic_baseline",
                "twin_minus_true_cost_median_unique_baseline",
                "unique_perturbed_reciprocal_localised_share"):
        assert key in probes_summary["summary"]


def test_run_report_end_to_end_tmp(tmp_path):
    retained, probes_summary, analytic = _fab_summaries()
    (tmp_path / "retained.json").write_text(json.dumps(retained), encoding="utf-8")
    (tmp_path / "probes_summary.json").write_text(
        json.dumps(probes_summary), encoding="utf-8")
    (tmp_path / "analytic.json").write_text(json.dumps(analytic), encoding="utf-8")
    (tmp_path / "PREREGISTRATION.json").write_text(
        json.dumps({"code_sha256": w48._code_sha256()}), encoding="utf-8")
    out = w48.run_report(tmp_path)  # exercises check_preregistration + verdicts + report
    assert "H1_sampling_aliasing" in out["hypotheses"]
    assert (tmp_path / "REPORT.md").exists()
    assert (tmp_path / "SHA256SUMS.txt").exists()
