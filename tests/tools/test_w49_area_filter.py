"""W49 unit tests: quadrature derivation properties, matcher smoke,
Stage A gate logic on fabricated records, Stage B transition logic,
and fail-closed preregistration guards.  No retained outcomes are read
except through the allowlist refusal test.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import w49_area_filter as w49  # noqa: E402


# --- quadrature derivation --------------------------------------------------

def test_identity_footprint_is_2x2_midpoint_over_pixel():
    q = w49.footprint_quad(np.eye(2), "sample") 
    assert q["ns"] == (2, 2)
    assert q["n_points"] == 4
    pts = {tuple(np.round(p, 6)) for p in q["offsets"]}
    assert pts == {(-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)}
    qt = w49.footprint_quad(np.eye(2), "template")
    assert qt["ns"] == (2, 2)


def test_minified_common_footprint_halfwidths():
    # Column convention: sampling y is compressed by 0.47.
    J = np.diag([1.0, 0.47])
    qs = w49.footprint_quad(J, "sample")
    qt = w49.footprint_quad(J, "template")
    # sampling pixel (0.5 support) governs the compressed axis in both.
    assert qs["halfwidths"][1] == pytest.approx(0.5)
    assert qt["halfwidths"][1] == pytest.approx(0.5 / 0.47)
    assert qt["halfwidths"][0] == pytest.approx(0.5)
    assert qt["ns"][1] == int(math.ceil(2 * (0.5 / 0.47) / 0.5))


def test_magnified_template_pixel_governs_sampling_footprint():
    J = np.diag([2.0, 1.0])
    qs = w49.footprint_quad(J, "sample")
    assert qs["halfwidths"][0] == pytest.approx(1.0)  # sigma/2 = 1 > 0.5 support


def test_quadrature_symmetric_mean_zero():
    J = w49._rot(30.0) @ np.diag([1.0, 0.47])
    for role in ("sample", "template"):
        q = w49.footprint_quad(J, role)
        assert np.allclose(q["offsets"].mean(axis=0), [0.0, 0.0], atol=1e-12)
        assert q["n_points"] == q["ns"][0] * q["ns"][1]


def test_constant_image_preserved_exactly():
    lum = np.full((32, 32), 0.37)
    pos = np.array([[10.3, 11.7], [16.5, 16.5]])
    for J in (np.eye(2), w49._rot(30.0) @ np.diag([1.0, 0.47]),
              np.diag([2.5, 0.3])):
        for role in ("sample", "template"):
            q = w49.footprint_quad(J, role, image_shape=lum.shape)
            vals, valid, _ = w49.area_sample_many(lum, pos, q)
            assert bool(valid.all())
            assert np.allclose(vals, 0.37, atol=1e-12)


def test_ramp_image_preserved_exactly():
    yy, xx = np.mgrid[0:64, 0:64].astype(float)
    lum = 0.30 + 0.004 * xx - 0.003 * yy
    pos = np.array([[20.3, 21.7], [32.5, 32.5], [40.1, 25.9]])
    truth = 0.30 + 0.004 * pos[:, 0] - 0.003 * pos[:, 1]
    for J in (np.eye(2), w49._rot(30.0) @ np.diag([1.0, 0.47])):
        for role in ("sample", "template"):
            q = w49.footprint_quad(J, role, image_shape=lum.shape)
            vals, valid, _ = w49.area_sample_many(lum, pos, q)
            assert bool(valid.all())
            assert np.allclose(vals, truth, atol=1e-12)


def test_area_beats_point_on_fractional_phase_sinusoid():
    # Cross-grid disagreement at a common continuous position: the
    # matcher compares samples between two grids at different phase.
    centre = 64.0
    positions = np.array([[centre + dx, centre + dy]
                          for dx in np.linspace(-3.0, 3.0, 13)
                          for dy in np.linspace(-3.0, 3.0, 13)])
    for J, role, delta in ((np.eye(2), "sample", (0.5, 0.5)),
                           (w49._rot(30.0) @ np.diag([1.0, 0.47]), "sample", (0.5, 0.5)),
                           (w49._rot(30.0) @ np.diag([1.0, 0.47]), "template", (0.37, 0.68))):
        out = w49.sinusoid_phase_case_errors(J, role, (0.32, 0.21), delta, positions)
        assert out["area_better_rms"] is True, out
        assert out["area_rms_disagreement"] < out["point_rms_disagreement"]


def test_degenerate_huge_footprint_truncated_and_invalid():
    q = w49.footprint_quad(np.diag([1e-4, 1e-4]), "template", image_shape=(144, 144))
    assert q["degenerate"] is True
    lum = np.random.default_rng(0).random((144, 144))
    vals, valid, _ = w49.area_sample_many(lum, np.array([[72.0, 72.0]]), q)
    assert not bool(valid[0])


# --- matcher smoke (identity camera, fractional centre) ----------------------

def _identity_fixture():
    import w47_repeat_validity as w47mod
    rng = np.random.default_rng(1234)
    tile = w47mod._normalise_tile(w47mod._smooth_edge(rng.random((64, 64)), 3))
    cam = {"params9": [100.0, 100.0, 32.0, 32.0, 0, 0, 0, 0, 0],
           "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0],
           "width": 64, "height": 64}
    P = np.array([0.005, 0.005, 1.0])  # projects to (32.5, 32.5)
    srcs = [{"view": 2 + j, "cam": cam, "lum": tile, "uv": (32.5, 32.5)}
            for j in range(3)]
    tgt = {"view": 1, "cam": cam, "lum": tile, "uv": None}
    return P, tgt, srcs, (32.5, 32.5)


def test_candidate_matcher_identity_credible_localised():
    P, tgt, srcs, true_uv = _identity_fixture()
    rec = w49.evaluate_pair_area(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
    assert rec["credible"] is True, rec.get("failure_category")
    w = rec["best_centre_subpixel"]
    assert math.hypot(w[0] - true_uv[0], w[1] - true_uv[1]) <= 2.0
    # reverse cycle actually ran with area sampling
    assert rec["filter_cost"]["points_evaluated"] > rec["filter_cost"]["baseline_points"] > 0


def test_candidate_matcher_flat_and_shuffled_rejected():
    P, tgt, srcs, _ = _identity_fixture()
    flat_tgt = dict(tgt); flat_tgt["lum"] = np.full_like(tgt["lum"], 0.5)
    rec_flat = w49.evaluate_pair_area(P, flat_tgt, srcs, np.array([0.0, 0.0, 1.0]))
    assert rec_flat["credible"] is False
    wrong_srcs = [dict(e, uv=(e["uv"][0] + 15.0, e["uv"][1] + 10.0)) for e in srcs]
    rec_wrong = w49.evaluate_pair_area(P, tgt, wrong_srcs, np.array([0.0, 0.0, 1.0]))
    assert rec_wrong["credible"] is False


# --- Stage A assignments / gate logic (fabricated records) -------------------

def test_stage_a_assignments_deterministic_and_balanced():
    a = w49.stage_a_assignments(); b = w49.stage_a_assignments()
    assert a == b
    assert len(a) == 24
    assert {x["angle_level"] for x in a} == {2}
    counts = {i: sum(1 for x in a if x["brightness_index"] == i) for i in range(3)}
    assert counts == {0: 8, 1: 8, 2: 8}


def _fab_stage_a_records(primary_cand_ok=12, primary_base_ok=0, pooled_extra_cand=0,
                         periodic_credible=0, shuffled_credible=0, flat_credible=0):
    rows = []
    geoms = 24
    for method in ("baseline", "candidate"):
        for tk in ("unique", "periodic"):
            for freq in ("smooth", "fine"):
                for phase in ("int", "half"):
                    for gi in range(geoms):
                        primary = (tk == "unique" and freq == "fine" and phase == "half")
                        ok = False
                        if primary and method == "candidate" and gi < primary_cand_ok:
                            ok = True
                        if primary and method == "baseline" and gi < primary_base_ok:
                            ok = True
                        if (not primary) and tk == "unique" and method == "candidate" \
                                and gi < pooled_extra_cand:
                            ok = True
                        cred = ok or (tk == "periodic" and method == "candidate"
                                      and gi < periodic_credible)
                        rows.append({
                            "geom_id": gi, "method": method, "case_type": "main",
                            "texture_kind": tk, "texture_freq": freq, "phase": phase,
                            "category": "accepted_correct" if ok else "ambiguous_uniqueness",
                            "winner_localized": ok, "credible": bool(cred),
                            "credible_correct": bool(ok),
                            "score_time_s": 0.01 if method == "baseline" else 0.03,
                            "filter_points_evaluated": 900 if method == "candidate" else None,
                            "baseline_equivalent_points": 100 if method == "candidate" else None,
                            "quad_sample_points_median_over_views": 9 if method == "candidate" else None,
                            "quad_template_points_median_over_views": 15 if method == "candidate" else None,
                        })
        if method == "candidate":
            for gi in range(geoms):
                rows.append({
                    "geom_id": gi, "method": method, "case_type": "negative_shuffled",
                    "texture_kind": "unique", "texture_freq": "fine", "phase": "half",
                    "category": "credible_match" if gi < shuffled_credible else "ambiguous_uniqueness",
                    "winner_localized": False, "credible": bool(gi < shuffled_credible),
                    "credible_correct": False, "score_time_s": 0.03,
                    "filter_points_evaluated": 900, "baseline_equivalent_points": 100,
                    "quad_sample_points_median_over_views": 9,
                    "quad_template_points_median_over_views": 15})
                rows.append({
                    "geom_id": gi, "method": method, "case_type": "negative_flat",
                    "texture_kind": "unique", "texture_freq": "fine", "phase": "half",
                    "category": "credible_match" if gi < flat_credible else "flat_no_support",
                    "winner_localized": False, "credible": bool(gi < flat_credible),
                    "credible_correct": False, "score_time_s": 0.03,
                    "filter_points_evaluated": 900, "baseline_equivalent_points": 100,
                    "quad_sample_points_median_over_views": 9,
                    "quad_template_points_median_over_views": 15})
    return rows


def test_stage_a_gates_pass_on_fabricated_passing_records():
    s = w49.summarise_stage_a(_fab_stage_a_records(primary_cand_ok=12))
    assert s["primary"]["candidate"]["n"] == 12
    assert s["primary"]["paired_discordants"]["candidate_only"] == 12
    assert s["stage_a_pass"] is True, s["gates"]


def test_stage_a_gates_fail_each_preregistered_way():
    # primary fraction below 50%
    assert w49.summarise_stage_a(_fab_stage_a_records(primary_cand_ok=11))["stage_a_pass"] is False
    # no strict improvement (baseline equal)
    s = w49.summarise_stage_a(_fab_stage_a_records(primary_cand_ok=12, primary_base_ok=12))
    assert s["gates"]["primary_strict_improvement_over_baseline"] is False
    # periodic false accepts over 10% (3/24 = 12.5% -> wait periodic denom pooled = 96;
    # use 10 credible of 96 = 10.4%)
    s = w49.summarise_stage_a(_fab_stage_a_records(primary_cand_ok=12, periodic_credible=10))
    assert s["gates"]["periodic_false_accept_le_0.10"] is False
    # shuffled false accepts over 10% (3/24)
    s = w49.summarise_stage_a(_fab_stage_a_records(primary_cand_ok=12, shuffled_credible=3))
    assert s["gates"]["shuffled_false_accept_le_0.10"] is False


# --- Stage B transition logic ------------------------------------------------

def test_transition_slice_clean_conversion():
    base = {i: "accepted_correct" for i in range(10)}
    base.update({100 + i: "uniqueness_rejection_correct_localised" for i in range(5)})
    cand = dict(base)
    for i in range(2):
        cand[100 + i] = "accepted_correct"
    out = w49.transition_analysis(base, cand)
    sl = out["baseline_273_slice"]
    assert sl["converted_to_accepted_correct"] == 2
    assert sl["stayed_uniqueness_correct"] == 3
    assert sl["converted_to_wrong_winners_or_accepted_wrong"] == 0
    assert sl["converted_to_other_rejection_gates"] == 0


def test_transition_slice_wrong_and_other_conversions_counted():
    base = {100: "uniqueness_rejection_correct_localised",
            101: "uniqueness_rejection_correct_localised",
            102: "uniqueness_rejection_correct_localised"}
    cand = {100: "accepted_wrong",
            101: "reciprocal_rejection_correct_localised",
            102: "uniqueness_rejection_wrong_winner"}
    sl = w49.transition_analysis(base, cand)["baseline_273_slice"]
    assert sl["converted_to_wrong_winners_or_accepted_wrong"] == 2
    assert sl["converted_to_other_rejection_gates"] == 1


# --- guards ------------------------------------------------------------------

def test_retained_allowlist_refuses_blind(tmp_path):
    blind = w49.w48.W47_ROOT / "pairs.jsonl"
    with pytest.raises(w49.w48.W48Refusal):
        w49.w48.assert_retained_path(blind)
    with pytest.raises(w49.w48.W48Refusal):
        w49.w48.assert_retained_path(tmp_path / "controls_pairs.jsonl")


def test_preregistration_hash_guard_and_no_overwrite(tmp_path):
    for rel in w49.CODE_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("placeholder\n", encoding="utf-8")
    orig = w49.REPO
    w49.REPO = tmp_path
    try:
        hashes = w49._code_sha256()
        w49._check_hashes(hashes)
        tampered = dict(hashes); k = next(iter(tampered)); tampered[k] = "0" * 64
        with pytest.raises(w49.W49Refusal):
            w49._check_hashes(tampered)
        out = tmp_path / "ev"; out.mkdir(parents=True)
        (out / "PREREGISTRATION.json").write_text(
            json.dumps({"code_sha256": hashes}), encoding="utf-8")
        w49.check_preregistration(out)
        with pytest.raises(w49.W49Refusal):
            w49.write_preregistration(out)
    finally:
        w49.REPO = orig
