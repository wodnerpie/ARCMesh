"""W51 unit tests: half-grid surface/select logic, integer parity, parabolic
refinement (off-grid/boundary/twin/wrong-winner), W36-like 2x2 renderer,
assignments/eligibility, summary/verdict logic, preregistration guards.
No evaluation-cohort scoring; no retained/blind rows.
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

import w51_half_grid as w51  # noqa: E402
import w44_guided_completion as w44  # noqa: E402
import w45_corrected_correspondence as w45  # noqa: E402
import w46_warped_correspondence as w46  # noqa: E402
import w47_repeat_validity as w47  # noqa: E402
import w48_attribution as w48  # noqa: E402
import w50_truecost_decomposition as w50  # noqa: E402


# --- half-grid layout / tie priority -------------------------------------------

def test_half_offsets_layout_and_integer_subsequence():
    offs = w51.half_offsets(8)
    assert offs.shape == (33 * 33, 2)
    vals = np.unique(offs[:, 0])
    assert np.allclose(vals, -8 + 0.5 * np.arange(33))
    # dy outer / dx inner ascending; integer subsequence == W46/W44 order.
    assert offs[0].tolist() == [-8.0, -8.0]
    assert offs[1].tolist() == [-7.5, -8.0]
    assert offs[33].tolist() == [-8.0, -7.5]
    base = w44.search_grid(8, 2)[0].astype(float)
    sub = w51.integer_subgrid_offsets(offs)
    assert np.array_equal(sub, base)


def test_half_offsets_all_original_cells_present():
    offs = w51.half_offsets(8)
    s = {(float(x), float(y)) for x, y in offs}
    for dx in range(-8, 9):
        for dy in range(-8, 9):
            assert (float(dx), float(dy)) in s


# --- parabolic refinement -------------------------------------------------------

def test_parabolic_step_half_exact_quadratic_and_clamp():
    # c(x)=0.2+0.5*(x-0.37)^2 sampled at -0.5,0,+0.5 -> vertex 0.37 exactly.
    def c(x): return 0.2 + 0.5 * (x - 0.37) ** 2
    step = w51.parabolic_step_half(c(-0.5), c(0.0), c(0.5), 0.5)
    assert step == pytest.approx(0.37, abs=1e-12)
    # vertex far outside -> clamped to one half step, NOT one pixel.
    def c2(x): return 0.2 + 0.5 * (x - 3.0) ** 2
    assert w51.parabolic_step_half(c2(-0.5), c2(0.0), c2(0.5), 0.5) == pytest.approx(0.5)
    # non-finite / non-concave-up denom -> 0 (mirrors w45).
    assert w51.parabolic_step_half(float("nan"), 0.2, 0.3, 0.5) == 0.0
    assert w51.parabolic_step_half(0.1, 0.5, 0.1, 0.5) == 0.0


def _quad_surface(vx, vy, step=0.5, centre=(50.0, 50.0), base=0.20, curv=0.30):
    offs = w51.half_offsets(8, step)
    surf = base + curv * ((offs[:, 0] - vx) ** 2 + (offs[:, 1] - vy) ** 2)
    return offs, surf


def test_select_winner_recovers_offgrid_vertex():
    offs, surf = _quad_surface(0.37, -0.13)
    sel = w51.select_winner(offs, surf, (50, 50), 0.5)
    assert sel["winner_subpixel"] == pytest.approx([50.37, 49.87], abs=1e-9)
    assert sel["interior"] is True
    assert sel["best_cost"] == pytest.approx(float(np.min(surf)))


def test_select_winner_boundary_and_interior_pixel_units():
    # Vertex outside +x edge: winner at +8.0, no + neighbour -> step 0, not interior.
    offs, surf = _quad_surface(8.4, 0.0)
    sel = w51.select_winner(offs, surf, (50, 50), 0.5)
    assert sel["best_offset_px"] == [8.0, 0.0]
    assert sel["winner_subpixel"] == pytest.approx([58.0, 50.0])
    assert sel["interior"] is False
    # Winner at +7.5 IS interior (same pixel-unit gate: |off| < 8).
    offs, surf = _quad_surface(7.5, -7.5)
    sel = w51.select_winner(offs, surf, (50, 50), 0.5)
    assert sel["best_offset_px"] == [7.5, -7.5]
    assert sel["interior"] is True
    assert sel["winner_subpixel"] == pytest.approx([57.5, 42.5], abs=1e-9)


def test_select_winner_twin_tie_priority_and_zero_margin():
    offs = w51.half_offsets(8)
    surf = np.full(len(offs), 0.90)
    idx = {(float(o[0]), float(o[1])): i for i, o in enumerate(offs)}
    surf[idx[(0.0, 0.0)]] = 0.20   # true
    surf[idx[(6.0, 0.0)]] = 0.20   # physically periodic twin, equal cost
    sel = w51.select_winner(offs, surf, (50, 50), 0.5)
    # tie priority: dy outer, dx inner -> (0,0) scanned before (6,0); twin is
    # the uniqueness rival (>3 px) so margin is exactly 0 -> ambiguous.
    assert sel["best_offset_px"] == [0.0, 0.0]
    assert sel["second_cost"] == pytest.approx(0.20)
    assert sel["uniqueness_margin"] == pytest.approx(0.0, abs=1e-12)


def test_select_winner_wrong_winner_is_rival():
    offs = w51.half_offsets(8)
    surf = np.full(len(offs), 0.90)
    idx = {(float(o[0]), float(o[1])): i for i, o in enumerate(offs)}
    surf[idx[(0.5, 0.5)]] = 0.40   # true cell (half phase)
    surf[idx[(5.0, 0.0)]] = 0.10   # wrong winner
    sel = w51.select_winner(offs, surf, (50, 50), 0.5)
    assert sel["best_offset_px"] == [5.0, 0.0]
    assert sel["winner_subpixel"] == pytest.approx([55.0, 50.0])
    # rival for the wrong winner excludes <=3px around it; true cell is outside.
    assert sel["second_cost"] == pytest.approx(0.40)


def test_select_winner_integer_step_matches_w45_refine():
    # step=1.0 selection must reproduce w45 refine_winner_subpixel exactly.
    offs = w44.search_grid(8, 2)[0].astype(float)
    surf = 0.2 + 0.3 * ((offs[:, 0] - 0.37) ** 2 + (offs[:, 1] + 0.13) ** 2)
    k = int(np.nanargmin(surf))
    sx45, sy45 = w45.refine_winner_subpixel(offs, surf, k)
    sel = w51.select_winner(offs, surf, (50, 50), 1.0)
    assert sel["best_k"] == k
    assert sel["winner_subpixel"] == pytest.approx(
        [50 + offs[k][0] + sx45, 50 + offs[k][1] + sy45], abs=1e-12)


# --- identity-warp matcher fixture (half phase, shuffled) -----------------------

def _identity_fixture(true_uv=(32.5, 32.5), tile=None, wrong_uv=None):
    rng = np.random.default_rng(1234)
    if tile is None:
        tile = w47._normalise_tile(w47._smooth_edge(rng.random((64, 64)), 3))
    cam = {"params9": [100.0, 100.0, 32.0, 32.0, 0, 0, 0, 0, 0],
           "R": np.eye(3).tolist(), "t": [0.0, 0.0, 0.0], "width": 64, "height": 64}
    # P projects to true_uv under identity cam: x=(u-32)/100, y=(v-32)/100, z=1
    P = np.array([(true_uv[0] - 32.0) / 100.0, (true_uv[1] - 32.0) / 100.0, 1.0])
    uv = wrong_uv if wrong_uv is not None else true_uv
    srcs = [{"view": 2 + j, "cam": cam, "lum": tile, "uv": uv} for j in range(3)]
    tgt = {"view": 1, "cam": cam, "lum": tile, "uv": None}
    return P, tgt, srcs, cam


def test_half_evaluate_identity_half_phase_credible_correct():
    P, tgt, srcs, _cam = _identity_fixture()
    rec = w51.evaluate_pair_half(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
    assert rec["credible"] is True, rec.get("failure_category")
    assert rec["best_centre_grid"] == [32.5, 32.5]
    loc = math.hypot(rec["best_centre_subpixel"][0] - 32.5,
                     rec["best_centre_subpixel"][1] - 32.5) <= 2.0
    cls = w48.classify_failure(rec, loc)
    assert cls["category"] == "accepted_correct"


def test_half_evaluate_shuffled_wrong_templates_not_credible_correct():
    P, tgt, srcs, _cam = _identity_fixture(wrong_uv=(42.5, 38.5))
    rec = w51.evaluate_pair_half(P, tgt, srcs, np.array([0.0, 0.0, 1.0]))
    loc = False
    if rec.get("best_centre_subpixel") is not None:
        loc = math.hypot(rec["best_centre_subpixel"][0] - 32.5,
                         rec["best_centre_subpixel"][1] - 32.5) <= 2.0
    cls = w48.classify_failure(rec, loc)
    assert cls["category"] != "accepted_correct"


def test_half_forward_integer_parity_identity():
    P, tgt, srcs, _cam = _identity_fixture()
    n = np.array([0.0, 0.0, 1.0])
    sb = w46.forward_surface_warped(P, tgt, srcs, n)
    sh = w51.forward_surface_warped_half(P, tgt, srcs, n)
    assert sb["status"] == sh["status"] == "ok"
    sub = w51.integer_subgrid_indices(np.asarray(sh["offsets"]))
    diff = np.abs(np.asarray(sh["median_surface"])[sub] - np.asarray(sb["median_surface"]))
    both = np.isfinite(np.asarray(sb["median_surface"]))
    assert float(np.max(diff[both])) < 1e-9
    assert np.array_equal(np.asarray(sh["per_view_costs"])[:, sub],
                          np.asarray(sb["per_view_costs"]))
    assert sh["n_valid_templates"] == sb["n_valid_templates"]


def test_half_forward_integer_parity_warped_geometry():
    assign = w51.fresh_assignments()[-1]  # high angle
    geo = w47._geometry(assign)
    w51.shift_phase_xy([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], (0.5, 0.5))
    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
    rng = np.random.default_rng(np.random.SeedSequence([51999, 7]))
    fn = w48.make_fresh_texture("unique", "fine", rng, geo["period"])
    case_like = {"geo": geo, "texture_fn": fn}
    srcs = []
    for j, cam in enumerate(geo["src_cams"]):
        srcs.append({"view": 2 + j, "cam": cam,
                     "lum": w47._render_plane(cam, case_like),
                     "uv": w47._proj(cam, geo["P"])})
    tgt = {"view": 1, "cam": geo["tgt_cam"],
           "lum": w47._render_plane(geo["tgt_cam"], case_like), "uv": None}
    sb = w46.forward_surface_warped(geo["P"], tgt, srcs, geo["normal"])
    sh = w51.forward_surface_warped_half(geo["P"], tgt, srcs, geo["normal"])
    assert sb["status"] == sh["status"] == "ok"
    # integer subsequence order == baseline order
    assert np.array_equal(w51.integer_subgrid_offsets(np.asarray(sh["offsets"])),
                          np.asarray(sb["offsets"], dtype=float))
    sub = w51.integer_subgrid_indices(np.asarray(sh["offsets"]))
    mb = np.asarray(sb["median_surface"]); mh = np.asarray(sh["median_surface"])[sub]
    both = np.isfinite(mb) & np.isfinite(mh)
    assert int(both.sum()) > 200
    assert float(np.max(np.abs(mb[both] - mh[both]))) < 1e-9
    assert bool(np.all(np.isfinite(mb) == np.isfinite(mh)))
    # exact-true post-hoc score is a single-centre evaluation of the same costs
    ex = w51.score_centre_exact(geo["P"], tgt, srcs, geo["normal"], geo["true_uv"])
    assert ex["cost"] is not None and math.isfinite(ex["cost"])


def test_scorers_take_no_truth_argument():
    for fn in (w51.forward_surface_warped_half, w51.evaluate_pair_half):
        params = " ".join(inspect.signature(fn).parameters)
        assert "true" not in params and "heldout" not in params and "twin" not in params


# --- W36-like 2x2 renderer -------------------------------------------------------

def _one_case():
    assign = w51.fresh_assignments()[0]
    geo = w47._geometry(assign)
    w51.shift_phase_xy([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], (0.5, 0.5))
    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
    rng = np.random.default_rng(np.random.SeedSequence([51999, 0, 7]))
    fn = w48.make_fresh_texture("unique", "fine", rng, geo["period"])
    return {"geo": geo, "texture_fn": fn}, geo


def test_w36like_s2_constant_texture_quantized_exact():
    case, geo = _one_case()
    case = dict(case)
    case["texture_fn"] = lambda p, q: np.full_like(np.asarray(p, dtype=float), 0.37)
    img, rms = w51.render_plane_w36like(geo["tgt_cam"], case, geo["true_uv"], S=2)
    x0, x1, y0, y1 = w50.roi_box(geo["true_uv"], img.shape)
    expect = round(0.37 * 255) / 255.0
    assert np.allclose(img[y0:y1, x0:x1], expect)
    assert rms == pytest.approx(0.0, abs=1e-12)


def test_w36like_quantization_multiples_and_s1_identity():
    case, geo = _one_case()
    img2, _ = w51.render_plane_w36like(geo["tgt_cam"], case, geo["true_uv"], S=2)
    assert np.allclose(img2 * 255, np.round(img2 * 255))
    # S=1 integrated (pre-quantization point field) == W50 point rendering.
    pt = w50.render_plane_point(geo["tgt_cam"], case)
    s1 = w50.render_plane_integrated_full(geo["tgt_cam"], case, 1)
    assert float(np.max(np.abs(pt - s1))) < 1e-12
    # S=2 subcell centres are exactly +/-0.25 px (2x2 average, W29-style).
    assert w51.subcell_offsets(2).tolist() == [-0.25, 0.25]


# --- assignments / eligibility ---------------------------------------------------

def test_assignments_deterministic_balanced_disjoint():
    a = w51.fresh_assignments(); b = w51.fresh_assignments()
    assert a == b and len(a) == 48
    assert sum(1 for x in a if x["angle_level"] == 0) == 24
    assert sum(1 for x in a if x["angle_level"] == 2) == 24
    assert w51.SEED not in (47047, 48048, 49049, 50050)


def test_offgrid_fracs_off_half_grid():
    for gi in range(48):
        fx, fy = w51.offgrid_frac(gi)
        for f in (fx, fy):
            d = min(abs(f - 0.0), abs(f - 0.5), abs(f - 1.0))
            assert d >= 0.12 - 1e-12, (gi, fx, fy)
        assert w51.offgrid_frac(gi) == (fx, fy)  # deterministic


def test_eligibility_one_geometry_metrics():
    assign = w51.fresh_assignments()[0]
    geo = w47._geometry(assign)
    w51.shift_phase_xy([geo["tgt_cam"]] + list(geo["src_cams"]), geo["true_uv"], (0.5, 0.5))
    geo["true_uv"] = w47._proj(geo["tgt_cam"], geo["P"])
    geo["twin_uv"] = w47._proj(geo["tgt_cam"], geo["P"] + geo["V"])
    src_uvs = [w47._proj(c, geo["P"]) for c in geo["src_cams"]]
    ok, reasons, metrics = w51._eligible(geo, src_uvs)
    assert ok, reasons
    assert 4.5 <= metrics["twin_distance_px"] <= 7.5
    assert metrics["footprint_err_median_px"] <= 0.35
    assert metrics["footprint_err_max_px"] <= 0.75


def test_planned_counts():
    c = w51._planned_counts()
    assert c["unique_cases"] == 288
    assert c["periodic_cases"] == 192
    assert c["shuffled_cases"] == 192
    assert c["primary_fine_high_half"] == 24
    assert c["primary_fine_high_offgrid"] == 24


# --- summary / verdict on fabricated records -------------------------------------

def _fab(geom_id, case_kind, phase="half", freq="fine", angle="high",
         cand_correct=False, base_correct=False, cand_cat=None, base_cat=None,
         parity_mismatch=False):
    def down(ok_correct, cat):
        c = cat or ("accepted_correct" if ok_correct else "uniqueness_rejection_correct_localised")
        return {"category": c, "credible": bool(ok_correct or c == "accepted_wrong"),
                "credible_correct": bool(c == "accepted_correct"),
                "accepted_wrong": bool(c == "accepted_wrong"),
                "winner_localized": True, "dist_to_true_px": 0.5,
                "reciprocal_evaluated": False, "reciprocal_ok": None,
                "recip_pass_fraction": None, "gates": {}}

    def metrics(cost):
        return {"cost_nearest": cost, "margin_nearest": 0.10,
                "margin_nearestcell": 0.10, "cost_exact": cost - 0.05,
                "winner_subpixel": [50.0, 50.0], "dist_to_true_px": 0.5}

    return {"geom_id": geom_id, "case_kind": case_kind,
            "angle_label": angle, "angle_level": 2 if angle == "high" else 0,
            "texture_kind": "unique" if case_kind == "unique" else case_kind,
            "texture_freq": freq, "phase": phase,
            "true_uv": [50.5, 50.5], "twin_uv": [56.5, 50.5],
            "baseline": {"downstream": down(base_correct, base_cat), "metrics": metrics(0.30)},
            "candidate": {"downstream": down(cand_correct, cand_cat), "metrics": metrics(0.25)},
            "exact_true": {"cost": 0.20, "n_valid": 3, "n_agree": 3},
            "paired_parity": {"max_abs_diff": 1.0 if parity_mismatch else 0.0,
                              "mismatch": parity_mismatch},
            "reverse_at_true": {"ok": True}}


def _pass_records():
    rows = []
    for gi in range(20):  # fine/high/half: cand 10/20, base 9/20 (strict >)
        rows.append(_fab(gi, "unique", cand_correct=gi < 10, base_correct=gi < 9))
    for gi in range(20):  # fine/high/offgrid: cand 10/20, base 0/20
        rows.append(_fab(gi, "unique", phase="offgrid", cand_correct=gi < 10))
    for gi in range(10):  # periodic negatives: cand credible_any 1/10
        rows.append(_fab(gi, "periodic", cand_cat="accepted_correct" if gi == 0 else None))
    for gi in range(10):  # shuffled negatives: cand credible 0/10
        rows.append(_fab(gi, "shuffled"))
    return rows


def test_verdict_pass_on_fabricated():
    s = w51.summarise(_pass_records())
    assert s["verdict"]["headline"] == "PASS_HALF_GRID_RESCUE", s["verdict"]
    assert s["verdict"]["gates"]["primary_half_strict_improvement"] is True


def test_verdict_fail_without_strict_improvement():
    rows = _pass_records()
    for r in rows[:20]:
        # make baseline equal candidate (10/20) in the half stratum
        r["baseline"]["downstream"] = dict(r["baseline"]["downstream"],
                                           category="accepted_correct", credible=True,
                                           credible_correct=True)
    s = w51.summarise(rows)
    assert s["verdict"]["headline"] == "FAIL_HALF_GRID_NO_RESCUE"
    assert s["verdict"]["gates"]["primary_half_strict_improvement"] is False


def test_verdict_fail_negative_over_10pct():
    rows = _pass_records()
    for r in rows:
        if r["case_kind"] == "periodic":
            r["candidate"]["downstream"] = dict(
                r["candidate"]["downstream"], category="accepted_wrong",
                credible=True, accepted_wrong=True)
    s = w51.summarise(rows)
    assert s["verdict"]["headline"] == "FAIL_HALF_GRID_NO_RESCUE"
    assert s["verdict"]["gates"]["periodic_candidate_credible_any_le_0.10"] is False


def test_verdict_inconclusive_and_parity_precedence():
    rows = [r for r in _pass_records()
            if not (r["case_kind"] == "unique" and r["phase"] == "half")][:25]
    # drop half stratum below 20 by construction above (0 remain) -> inconclusive
    s = w51.summarise(rows)
    assert s["verdict"]["headline"] == "INCONCLUSIVE_SUPPORT"
    rows = _pass_records()
    rows[0]["paired_parity"] = {"max_abs_diff": 0.5, "mismatch": True}
    s2 = w51.summarise(rows)
    assert s2["verdict"]["headline"] == "MEASUREMENT_INVALID_PARITY_MISMATCH"


# --- guards ---------------------------------------------------------------------

def test_preregistration_hash_guard_and_no_overwrite(tmp_path):
    for rel in w51.CODE_FILES:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("placeholder\n", encoding="utf-8")
    orig = w51.REPO
    w51.REPO = tmp_path
    try:
        hashes = w51._code_sha256()
        w51._check_hashes(hashes)
        tampered = dict(hashes); k = next(iter(tampered)); tampered[k] = "0" * 64
        with pytest.raises(w51.W51Refusal):
            w51._check_hashes(tampered)
        out = tmp_path / "ev"; out.mkdir(parents=True)
        (out / "PREREGISTRATION.json").write_text(
            json.dumps({"code_sha256": hashes}), encoding="utf-8")
        w51.check_preregistration(out)
        with pytest.raises(w51.W51Refusal):
            w51.write_preregistration(out)
    finally:
        w51.REPO = orig
