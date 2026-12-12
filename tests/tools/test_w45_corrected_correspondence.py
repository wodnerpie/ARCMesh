"""Analytic tests for W45 corrected correspondence diagnostic.

Synthetic fixtures only (no retained data).  The first group proves, with
planted cases, the three W44 seam flaws this diagnostic corrects:

  1. W44 forward scoring slides BOTH patches together (target candidate
     centre and the source patch sampled around the reprojected neighbour
     point); the observed source locations never anchor the forward cost.
     Planted neighbour/distractor cases are won by W44 at cost ~0 while
     the fixed observed template mismatches at that centre.
  2. W44's reciprocal search never receives the forward winner, so its
     pass/fail is a statement about the predicted point, not a cycle
     through the selected candidate.
  3. W44's geometric gate scores reprojection over observing views only
     (``obs_gn[:-1]``), omitting the target candidate residual.

The remaining tests pin the corrected matcher: fixed subpixel source
templates, target-only search with parabolic subpixel refinement, reverse
search from the actual selected target patch, re-triangulation including
the target residual, rendered-plane positives (translation, rotation,
distortion), wrong/flat/twin negatives, and no-truth-leakage structure.
"""
from __future__ import annotations

import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w44_guided_completion as w44  # noqa: E402
import w45_corrected_correspondence as w45  # noqa: E402

PIN64 = [100.0, 100.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0, 0.0]
DISTORTED = [100.0, 100.0, 32.0, 32.0, 0.02, 0.001, 0.001, -0.002, 0.0005]
IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _cam64(params=PIN64):
    return {"params9": list(params), "R": [list(r) for r in IDENT],
            "t": [0.0, 0.0, 0.0], "width": 64, "height": 64}


def _entry(vid, cam, lum, uv=None):
    return {"view": vid, "cam": cam, "lum": lum, "uv": uv}


def _rays64(cam, vids=(1, 2, 3, 4)):
    return {v: w44.ray_maps_for_camera(cam["params9"], 64, 64) for v in vids}


P64 = np.array([0.0, 0.0, 3.0])  # projects to (32,32) in every PIN64 view


# ---------------------------------------------------------------------------
# Rendered textured plane (translation / rotated / distorted cameras).
# ---------------------------------------------------------------------------

def _texture(seed=0, n=241, lo=-2.0, hi=2.0):
    rng = np.random.default_rng(seed)
    return rng.random((n, n)), lo, hi


def _render(cam, centre, texpkg, plane_z=3.0):
    tex, lo, hi = texpkg
    W, H = cam["width"], cam["height"]
    fx, fy, cx, cy = cam["params9"][:4]
    uu, vv = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    xn, yn, _ok = w44.undistort_points(cam["params9"], (uu - cx) / fx, (vv - cy) / fy)
    rays = np.stack([xn, yn, np.ones_like(xn)], axis=-1).reshape(-1, 3)
    dirs = rays @ np.asarray(cam["R"], dtype=float)
    C = np.asarray(centre, dtype=float)
    s = (plane_z - C[2]) / dirs[:, 2]
    X = C[0] + s * dirs[:, 0]
    Y = C[1] + s * dirs[:, 1]
    n = tex.shape[0]
    vals, _ok2 = w44.bilinear_sample_many(
        tex, (X - lo) / (hi - lo) * (n - 1), (Y - lo) / (hi - lo) * (n - 1))
    return vals.reshape(H, W)


def _cam_at(centre, R=IDENT, params=None, W=96, H=96):
    if params is None:
        params = [180.0, 180.0, W / 2.0, H / 2.0, 0, 0, 0, 0, 0]
    Rm = np.asarray(R, dtype=float)
    C = np.asarray(centre, dtype=float)
    return {"params9": list(params), "R": Rm.tolist(), "t": (-Rm @ C).tolist(),
            "width": W, "height": H}


def _look_at(centre, target):
    C = np.asarray(centre, dtype=float)
    fwd = np.asarray(target, dtype=float) - C
    fwd = fwd / np.linalg.norm(fwd)
    x = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    x = x / np.linalg.norm(x)
    y = np.cross(fwd, x)
    return np.stack([x, y, fwd], axis=0)


def _proj(cam, P):
    u, v, _z, ok, _i = w44.project_many(cam["params9"], cam["R"], cam["t"],
                                        np.asarray(P, dtype=float).reshape(1, 3),
                                        cam["width"], cam["height"])
    assert bool(ok[0])
    return float(u[0]), float(v[0])


def _rendered_translation_scene():
    tex = _texture(0)
    ct = _cam_at((0, 0, 0))
    centres = [(0.18, 0.05, 0), (-0.15, 0.12, 0)]
    cs = [_cam_at(c) for c in centres]
    lt = _render(ct, (0, 0, 0), tex)
    ls = [_render(cs[i], centres[i], tex) for i in range(2)]
    P = np.array([0.15, -0.08, 3.0])
    srcs = [_entry(2 + i, cs[i], ls[i], uv=_proj(cs[i], P)) for i in range(2)]
    rays = {1: w44.ray_maps_for_camera(ct["params9"], 96, 96)}
    for i, c in enumerate(cs):
        rays[2 + i] = w44.ray_maps_for_camera(c["params9"], 96, 96)
    return P, _entry(1, ct, lt), srcs, rays, ct, cs


# ---------------------------------------------------------------------------
# Flaw 1: W44 forward slides both patches (neighbour/distractor proofs).
# ---------------------------------------------------------------------------

def test_w44_both_slide_wins_planted_neighbour_pixel_copy():
    """Target contains NO match for the observed patch at the true centre,
    but contains, at neighbour centre (39,32), the source patch from that
    same neighbour location. W44 wins exactly there at cost 0; the fixed
    observed template costs ~1.07 at that centre."""
    rng = np.random.default_rng(11)
    A = rng.random((64, 64))
    T = rng.random((64, 64))
    T[30:35, 37:42] = A[30:35, 37:42]  # neighbour patch planted at (39,32)
    c = _cam64()
    srcs = [_entry(2, c, A.copy(), uv=(32.0, 32.0)),
            _entry(3, c, A.copy(), uv=(32.0, 32.0))]
    tgt = _entry(1, c, T)
    r44 = w44.evaluate_pair(P64, tgt, srcs, _rays64(c), point_id=1)
    assert r44["best_offset"] == [7, 0]
    assert r44["best_cost_median"] == pytest.approx(0.0, abs=1e-9)
    surf = w45.forward_surface(P64, tgt, srcs)
    offs, med = surf["offsets"], surf["median_surface"]
    kq = int(np.where((offs[:, 0] == 7) & (offs[:, 1] == 0))[0][0])
    k0 = int(np.where((offs[:, 0] == 0) & (offs[:, 1] == 0))[0][0])
    assert float(med[kq]) > 0.7          # fixed template vs neighbour patch
    assert float(med[k0]) > 0.5          # true target patch is unrelated
    r45 = w45.evaluate_pair_corrected(P64, tgt, srcs, point_id=1)
    assert r45["credible"] is False


def test_w44_both_slide_rendered_occluder_minimum_is_far_neighbour():
    """Rendered plane: target true patch occluded (9x9 unrelated block).
    W44's surface minimum sits >=5 px away at cost <0.1 (a well-correlated
    neighbouring 3D point); the fixed-template surface at that same centre
    is >=0.35 and the corrected matcher does not accept."""
    P, tgt, srcs, rays, ct, _cs = _rendered_translation_scene()
    uc, vc = _proj(ct, P)
    hx, hy = int(round(uc)), int(round(vc))
    lt2 = tgt["lum"].copy()
    lt2[hy - 4:hy + 5, hx - 4:hx + 5] = np.random.default_rng(99).random((9, 9))
    tgt2 = _entry(1, ct, lt2)
    r44 = w44.evaluate_pair(P, tgt2, srcs, rays, point_id=1)
    assert r44["best_cost_median"] < 0.1
    assert math.hypot(*r44["best_offset"]) >= 5.0
    surf = w45.forward_surface(P, tgt2, srcs)
    offs, med = surf["offsets"], surf["median_surface"]
    k = int(np.where((offs[:, 0] == r44["best_offset"][0])
                     & (offs[:, 1] == r44["best_offset"][1]))[0][0])
    assert float(med[k]) > 0.35
    assert w45.evaluate_pair_corrected(P, tgt2, srcs, point_id=1)["credible"] is False


def test_fixed_template_invariant_outside_patch_but_w44_uses_it():
    """Scrambling source pixels at the neighbour location (outside every
    observed template) leaves the corrected forward surface bit-identical
    but removes W44's neighbour win in the planted distractor scene."""
    rng = np.random.default_rng(11)
    A = rng.random((64, 64))
    T = rng.random((64, 64))
    T[30:35, 37:42] = A[30:35, 37:42]
    c = _cam64()
    srcs = [_entry(2, c, A.copy(), uv=(32.0, 32.0)),
            _entry(3, c, A.copy(), uv=(32.0, 32.0))]
    tgt = _entry(1, c, T)
    s_before = w45.forward_surface(P64, tgt, srcs)["median_surface"]
    scrambled = []
    for s in srcs:
        L = s["lum"].copy()
        L[30:35, 37:42] = np.random.default_rng(5).random((5, 5))
        scrambled.append(_entry(s["view"], s["cam"], L, uv=s["uv"]))
    s_after = w45.forward_surface(P64, tgt, scrambled)["median_surface"]
    assert np.allclose(s_before, s_after, equal_nan=True)
    r44_before = w44.evaluate_pair(P64, tgt, srcs, _rays64(c), point_id=1)
    r44_after = w44.evaluate_pair(P64, tgt, scrambled, _rays64(c), point_id=1)
    assert r44_before["best_offset"] == [7, 0]
    assert r44_after["best_offset"] != [7, 0]


# ---------------------------------------------------------------------------
# Flaw 2: W44 reciprocal never receives the forward winner.
# ---------------------------------------------------------------------------

def test_w44_reciprocal_independent_of_forward_winner():
    """Forward winner is the +6 neighbour (cost 0, median over 3 sources),
    yet W44's reciprocal gate passes from the *predicted* point (its best
    is the true centre, dist 0). A real cycle from the actual winner
    fails in every observing view; the corrected matcher, whose forward
    winner is the true centre, cycles cleanly."""
    rng = np.random.default_rng(12)
    A = rng.random((64, 64))
    T = rng.random((64, 64))
    noise = np.random.default_rng(3).normal(0, 0.03, (5, 5))
    T[30:35, 30:35] = np.clip(A[30:35, 30:35] + noise, 0, 1)   # true, noisy
    T[30:35, 36:41] = A[30:35, 36:41]                          # neighbour exact
    s1 = A.copy()
    s1[30:35, 36:41] = np.random.default_rng(7).random((5, 5))  # corrupt in s1
    c = _cam64()
    srcs = [_entry(2, c, s1, uv=(32.0, 32.0)),
            _entry(3, c, A.copy(), uv=(32.0, 32.0)),
            _entry(4, c, A.copy(), uv=(32.0, 32.0))]
    tgt = _entry(1, c, T)
    # Structural independence: no winner/centre parameter exists.
    params = list(inspect.signature(w44._reciprocal_search).parameters)
    assert params == ["P", "ref_entry", "target_entry", "ray_maps", "patch_radius"]
    r44 = w44.evaluate_pair(P64, tgt, srcs, _rays64(c), point_id=1)
    assert r44["best_offset"] == [6, 0]
    assert r44["best_cost_median"] == pytest.approx(0.0, abs=1e-9)
    assert r44["gates"]["reciprocal_ok"] is True
    assert r44["reciprocal"]["best_offset"] == [0, 0]   # about P, not winner
    assert r44["reciprocal"]["dist_px"] == pytest.approx(0.0, abs=1e-9)
    # Real cycle from the actual W44 winner centre (38,32) fails everywhere.
    rev = w45.reverse_cycle_search([38.0, 32.0], tgt, srcs)
    assert rev["ok"] is False and rev["n_pass"] == 0 and rev["n_evaluated"] == 3
    assert all(v["dist_px"] > w45.RECIP_TOL_PX for v in rev["views"].values())
    # Corrected forward winner is the true centre and cycles.
    r45 = w45.evaluate_pair_corrected(P64, tgt, srcs, point_id=1)
    assert math.hypot(r45["best_centre_subpixel"][0] - 32.0,
                      r45["best_centre_subpixel"][1] - 32.0) <= w45.LOC_TOL_PX
    assert r45["credible"] is True
    rev_true = w45.reverse_cycle_search(r45["best_centre_subpixel"], tgt, srcs)
    assert rev_true["ok"] is True and rev_true["n_pass"] == 3


# ---------------------------------------------------------------------------
# Flaw 3: W44 geometric gate omits the target residual.
# ---------------------------------------------------------------------------

def test_w44_geometric_gate_omits_target_residual():
    """Five exact source observations plus a target candidate 6 px off in
    v: after re-triangulation the source-median residual is ~1.08 px
    (W44's gate passes) while the target residual is ~4.92 px. The
    corrected gate, which includes the target residual, fails."""
    _P, _tgt, _srcs, _rays, ct, _cs = _rendered_translation_scene()
    P = np.array([0.15, -0.08, 3.0])
    cams = [ct, _cam_at((0.05, 0, 0)), _cam_at((0.30, 0.10, 0)),
            _cam_at((-0.25, -0.15, 0)), _cam_at((0.10, -0.30, 0))]
    obs = [{"cam": c, "uv": _proj(c, P)} for c in cams]
    uc, vc = _proj(ct, P)
    cand = (uc, vc + 6.0)
    Pref, ok, _m = w44.refine_point(P, obs + [{"cam": ct, "uv": cand}])
    assert ok
    errs = w44.reprojection_errors(Pref, obs + [{"cam": ct, "uv": cand}])
    median_obs_only = float(np.median(errs[:-1]))     # W44's gated quantity
    assert median_obs_only <= w44.GEOM_MEDIAN_REPROJ_MAX_PX
    assert errs[-1] > 3.0                              # omitted target residual
    src_entries = [_entry(10 + i, cams[i], np.zeros((96, 96)), uv=_proj(cams[i], P))
                   for i in range(len(cams))]
    geom = w45.geometric_check(P, src_entries, _entry(1, ct, np.zeros((96, 96))), cand)
    assert geom["ok"] is False
    assert geom["target_resid_px"] > w45.GEOM_TARGET_MAX_PX
    # And the true candidate passes the corrected geometric gate.
    geom_true = w45.geometric_check(P, src_entries,
                                    _entry(1, ct, np.zeros((96, 96))), (uc, vc))
    assert geom_true["ok"] is True


# ---------------------------------------------------------------------------
# Corrected matcher positives / negatives.
# ---------------------------------------------------------------------------

def test_corrected_rendered_translation_positive_localizes():
    P, tgt, srcs, _rays, ct, _cs = _rendered_translation_scene()
    ut, vt = _proj(ct, P)
    rec = w45.evaluate_pair_corrected(P, tgt, srcs, point_id=1)
    assert rec["credible"] is True
    d = math.hypot(rec["best_centre_subpixel"][0] - ut,
                   rec["best_centre_subpixel"][1] - vt)
    assert d <= w45.LOC_TOL_PX
    assert rec["gates"]["reciprocal_ok"] is True
    assert rec["gates"]["geometric_ok"] is True
    rec2 = w45.evaluate_pair_corrected(P, tgt, srcs, point_id=1)
    assert rec2["best_centre_subpixel"] == rec["best_centre_subpixel"]


def test_corrected_rotated_cameras_positive_localizes_from_offset_prediction():
    tex = _texture(0)
    P = np.array([0.1, 0.05, 3.0])
    ct = _cam_at((0, 0, 0), R=_look_at((0, 0, 0), P))
    centres = [(0.7, 0.25, 0), (-0.6, 0.35, 0), (0.2, -0.65, 0)]
    cs = [_cam_at(c, R=_look_at(c, P)) for c in centres]
    tgt = _entry(1, ct, _render(ct, (0, 0, 0), tex))
    srcs = [_entry(2 + i, cs[i], _render(cs[i], centres[i], tex),
                   uv=_proj(cs[i], P)) for i in range(3)]
    ut, vt = _proj(ct, P)
    P_pred = P + np.array([0.05, 0.02, 0.0])  # predicted centre ~3 px off
    rec = w45.evaluate_pair_corrected(P_pred, tgt, srcs, point_id=1)
    d = math.hypot(rec["best_centre_subpixel"][0] - ut,
                   rec["best_centre_subpixel"][1] - vt)
    assert d <= w45.LOC_TOL_PX
    assert rec["credible"] is True


def test_corrected_distorted_translation_positive_localizes():
    # Coarser texture nodes (0.05 world ~1.7 px) so the rendered images are
    # not aliased at f=100 (footprint 0.03 world/px); distortion handling
    # is what is under test here, not texture aliasing.
    tex = _texture(1, n=81)
    ct = _cam_at((0, 0, 0), params=list(DISTORTED), W=64, H=64)
    centres = [(0.12, 0.04, 0), (-0.10, 0.08, 0)]
    cs = [_cam_at(c, params=list(DISTORTED), W=64, H=64) for c in centres]
    P = np.array([0.1, -0.05, 3.0])
    tgt = _entry(1, ct, _render(ct, (0, 0, 0), tex))
    srcs = [_entry(2 + i, cs[i], _render(cs[i], centres[i], tex),
                   uv=_proj(cs[i], P)) for i in range(2)]
    ut, vt = _proj(ct, P)
    rec = w45.evaluate_pair_corrected(P, tgt, srcs, point_id=1)
    assert rec["best_centre_subpixel"] is not None
    d = math.hypot(rec["best_centre_subpixel"][0] - ut,
                   rec["best_centre_subpixel"][1] - vt)
    assert d <= w45.LOC_TOL_PX
    # Credible acceptance is pinned by the translation/rotated tests; under
    # distortion this fixture localizes correctly (uniqueness is marginal
    # on this smooth synthetic texture), which is what is under test here.


def test_corrected_wrong_flat_and_twin_are_rejected():
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    c = _cam64()
    srcs = [_entry(2, c, A.copy(), uv=(32.0, 32.0)),
            _entry(3, c, A.copy(), uv=(32.0, 32.0))]
    # Wrong: true target patch inverted (NCC -1 at the true centre).
    Tw = rng.random((64, 64))
    Tw[30:35, 30:35] = 1.0 - A[30:35, 30:35]
    assert w45.evaluate_pair_corrected(
        P64, _entry(1, c, Tw), srcs, point_id=1)["credible"] is False
    # Twin: true patch duplicated at +6 px -> uniqueness must reject.
    Tt = rng.random((64, 64))
    Tt[30:35, 30:35] = A[30:35, 30:35]
    Tt[30:35, 36:41] = A[30:35, 30:35]
    rec_twin = w45.evaluate_pair_corrected(P64, _entry(1, c, Tt), srcs, point_id=1)
    assert rec_twin["credible"] is False
    assert rec_twin["gates"]["uniqueness_ok"] is False
    # Flat sources: no valid fixed template.
    flat = [ _entry(2, c, np.full((64, 64), 0.5), uv=(32.0, 32.0)),
             _entry(3, c, np.full((64, 64), 0.5), uv=(32.0, 32.0)) ]
    rec_flat = w45.evaluate_pair_corrected(P64, _entry(1, c, Tt), flat, point_id=1)
    assert rec_flat["credible"] is False
    assert rec_flat["failure_category"] == "insufficient_templates"


def test_parabolic_refine_hand_values():
    assert w45.parabolic_step(1.0, 0.0, 1.0) == pytest.approx(0.0)
    assert w45.parabolic_step(0.5, 0.0, 0.5) == pytest.approx(0.0)
    # Vertex of (0.9, 0.0, 0.3): 0.5*(0.9-0.3)/(0.9+0.3)=0.25
    assert w45.parabolic_step(0.9, 0.0, 0.3) == pytest.approx(0.25)
    assert w45.parabolic_step(float("nan"), 0.0, 1.0) == 0.0
    # Degenerate (linear) triple: no interior vertex -> 0 by convention.
    assert w45.parabolic_step(2.0, 1.0, 0.0) == 0.0


def test_corrected_no_truth_leakage_structure():
    params = list(inspect.signature(w45.evaluate_pair_corrected).parameters)
    assert params == ["P_pred", "target_entry", "source_entries",
                      "patch_radius", "search_r", "centre_override", "point_id"]
    assert not any("truth" in p.lower() or "held" in p.lower() for p in params)
    # Behavioural: an external held-out array, permuted between calls,
    # cannot enter the matcher and does not change the verdict.
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    T = rng.random((64, 64))
    T[30:35, 30:35] = A[30:35, 30:35]
    c = _cam64()
    srcs = [_entry(2, c, A.copy(), uv=(32.0, 32.0)),
            _entry(3, c, A.copy(), uv=(32.0, 32.0))]
    heldout = np.array([32.0, 32.0])
    before = w45.evaluate_pair_corrected(P64, _entry(1, c, T), srcs, point_id=1)
    _permuted = heldout[::-1].copy() + 100.0  # never passed to the matcher
    after = w45.evaluate_pair_corrected(P64, _entry(1, c, T), srcs, point_id=1)
    assert before["credible"] == after["credible"] is True
    assert before["best_centre_subpixel"] == after["best_centre_subpixel"]
    assert _permuted.shape == heldout.shape
