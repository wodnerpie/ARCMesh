"""Unit tests for the W47 repeat-validity diagnostic (pre-freeze, synthetic).

Covers: exact-duplicate footprint behaviour under identity cameras,
footprint-coverage geometry for the physical periodic fixture,
texture identity/difference at true vs twin patch points, a
representative high-angle genuinely ambiguous repeat (must not be
credible), its matched unique control (must localize), close
non-identical distractor classification, shuffled wrong templates,
balanced frozen denominators, and the outcome classifier.
"""
from __future__ import annotations

import collections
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
import w46_warped_correspondence as w46  # noqa: E402
import w47_repeat_validity as w47  # noqa: E402

PIN64 = [100.0, 100.0, 32.0, 32.0, 0.0, 0.0, 0.0, 0.0, 0.0]
IDENT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
P64 = np.array([0.0, 0.0, 3.0])


def _cam64():
    return {"params9": list(PIN64), "R": [list(r) for r in IDENT],
            "t": [0.0, 0.0, 0.0], "width": 64, "height": 64}


def _entry(vid, cam, lum, uv=None):
    return {"view": vid, "cam": cam, "lum": lum, "uv": uv}


def _normalise(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Exact duplicate footprint: identity parity + uniqueness rejection.
# ---------------------------------------------------------------------------

def test_exact_duplicate_identity_footprint_is_axis_aligned():
    cam = _cam64()
    n = _normalise([0.3, -0.2, -1.0])
    disp, ok, centre = w46.displacements_between(cam, (32.37, 31.62), cam, P64, n)
    assert bool(np.all(ok)) and centre is not None
    assert float(np.max(np.abs(disp - w45.patch_offsets(2)))) < 1e-3


def test_exact_duplicate_identity_twin_rejected_by_uniqueness():
    rng = np.random.default_rng(13)
    A = rng.random((64, 64))
    cam = _cam64()
    srcs = [_entry(2, cam, A.copy(), uv=(32.0, 32.0)),
            _entry(3, cam, A.copy(), uv=(32.0, 32.0))]
    Tt = rng.random((64, 64))
    Tt[30:35, 30:35] = A[30:35, 30:35]
    Tt[30:35, 36:41] = A[30:35, 30:35]          # exact twin at +6 px, identity warp
    rec = w46.evaluate_pair_warped(P64, _entry(1, cam, Tt), srcs,
                                   _normalise([0.3, -0.2, -1.0]), point_id=1)
    assert rec["credible"] is False
    assert rec["gates"]["uniqueness_ok"] is False


def test_axis_aligned_plant_footprint_error_detected_under_warp():
    """The W46 plant metric: warped samples at the twin vs planted grid."""
    cam = _cam64()
    n = _normalise([-0.45, 0.18, -0.875])
    # Non-identity other camera: translated, so displacements warp.
    other = {"params9": list(PIN64), "R": IDENT, "t": [-0.35, -0.1, 0.0],
             "width": 64, "height": 64}
    disp, ok, _c = w46.displacements_between(cam, (32.3, 31.7), other, P64, n)
    assert bool(np.all(ok))
    err = np.linalg.norm(disp - w45.patch_offsets(2), axis=1)
    # A tilted plane viewed from a translated camera warps the footprint;
    # the axis-aligned plant cannot represent the warped twin footprint.
    assert float(np.sqrt(np.mean(err ** 2))) > 0.05


# ---------------------------------------------------------------------------
# Frozen assignment / denominators.
# ---------------------------------------------------------------------------

def test_assignment_balanced_margins_and_denominators():
    assert w47.CASES_PER_KIND == 144
    assert w47.SHUFFLED_CASES == 72
    for field, levels in (("angle_level", 3), ("distortion", 2), ("phase_index", 4),
                          ("aim_index", 4), ("direction_index", 4), ("brightness_index", 3)):
        counts = collections.Counter(str(a[field]) for a in w47.ASSIGNMENTS)
        assert len(counts) == levels
        assert len(set(counts.values())) == 1, (field, counts)
    assert [a["case_index"] for a in w47.ASSIGNMENTS] == list(range(144))


# ---------------------------------------------------------------------------
# Fixture prerequisites (geometry/texture only) on representative cases.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 17, 42, 91, 143])
@pytest.mark.parametrize("kind", ["unique", "repeat_exact", "repeat_realistic", "distractor_close"])
def test_prerequisites_pass_representative_cases(idx, kind):
    ok, metrics, reasons = w47.case_prerequisites(w47.build_case(idx, kind))
    assert ok, (idx, kind, reasons, metrics)
    assert w47.TWIN_DIST_MIN_PX <= metrics["twin_distance_px"] <= w47.TWIN_DIST_MAX_PX
    assert metrics["footprint_err_median_px"] <= w47.FOOTPRINT_MEDIAN_MAX_PX
    assert metrics["footprint_err_max_px"] <= w47.FOOTPRINT_MAX_MAX_PX
    dx, dy = metrics["twin_int_offset_from_pred"]
    assert abs(dx) <= w47.SEARCH_R and abs(dy) <= w47.SEARCH_R


def test_texture_identity_and_difference_bands():
    for kind, check in (("repeat_exact", lambda m: m["texture_max_abs_diff"] <= 1e-6),
                        ("repeat_realistic", lambda m: m["texture_max_abs_diff"] <= 1e-6),
                        ("unique", lambda m: m["texture_rms_diff"] >= w47.TEXTURE_UNIQUE_RMS_MIN),
                        ("distractor_close", lambda m: 0.05 <= m["texture_rms_diff"] <= 0.25
                         and m["distractor_tile_corr"] <= w47.DISTRACTOR_CORR_MAX)):
        _ok, metrics, _r = w47.case_prerequisites(w47.build_case(23, kind))
        assert check(metrics), (kind, metrics)


def test_periodic_texture_function_exactly_periodic_in_p():
    case = w47.build_case(5, "repeat_exact")
    geo = case["geo"]
    p = np.linspace(-0.4, 0.4, 37); q = np.linspace(-0.3, 0.3, 29)
    pp, qq = np.meshgrid(p, q)
    v0 = case["texture_fn"](pp.ravel(), qq.ravel())
    v1 = case["texture_fn"](pp.ravel() + geo["period"], qq.ravel())
    assert float(np.max(np.abs(v1 - v0))) <= 1e-9


# ---------------------------------------------------------------------------
# Matcher behaviour on representative rendered cases.
# ---------------------------------------------------------------------------

def _score(idx, kind):
    case = w47.build_case(idx, kind)
    ok, metrics, reasons = w47.case_prerequisites(case)
    assert ok, reasons
    return w47.score_case(case, metrics)


def test_genuinely_ambiguous_repeat_not_credible_unique_credible():
    rep = _score(11, "repeat_exact")
    assert rep["classification"]["credible"] is False
    uni = _score(11, "unique")
    assert uni["classification"]["localized_true"] is True
    assert uni["classification"]["outcome"] == "credible_true"


def test_realistic_repeat_not_credible():
    rep = _score(11, "repeat_realistic")
    assert rep["classification"]["credible"] is False


def test_distractor_never_credible_at_twin():
    rec = _score(11, "distractor_close")
    assert rec["classification"]["outcome"] != "credible_twin"
    assert rec["classification"]["false_accept"] is False


def test_shuffled_wrong_templates_not_credible():
    rec = _score(3, "shuffled_wrong")
    assert rec["classification"]["credible"] is False


def test_high_angle_case_localizes_unique():
    # Find the first high-angle (level 2) assignment deterministically.
    idx = next(a["case_index"] for a in w47.ASSIGNMENTS if a["angle_level"] == 2)
    rec = _score(idx, "unique")
    assert rec["classification"]["localized_true"] is True
    assert rec["warp_diagnostics"]["angle_median_deg"] > 20.0


# ---------------------------------------------------------------------------
# Classifier taxonomy.
# ---------------------------------------------------------------------------

def test_classifier_distinguishes_true_twin_other():
    true_uv, twin_uv = (50.0, 50.0), (56.0, 50.0)
    base = {"credible": True, "best_centre_subpixel": [50.4, 49.8]}
    c = w47.classify_record(base, true_uv, twin_uv)
    assert c["outcome"] == "credible_true" and c["false_accept"] is False
    c = w47.classify_record({**base, "best_centre_subpixel": [55.7, 50.2]}, true_uv, twin_uv)
    assert c["outcome"] == "credible_twin" and c["false_accept"] is True
    c = w47.classify_record({**base, "best_centre_subpixel": [44.0, 58.0]}, true_uv, twin_uv)
    assert c["outcome"] == "credible_other" and c["false_accept"] is True
    c = w47.classify_record({**base, "credible": False}, true_uv, twin_uv)
    assert c["outcome"] == "not_credible" and c["false_accept"] is False


def test_no_truth_in_scoring_signatures():
    for fn in (w47.score_case, w47.classify_record):
        params = list(inspect.signature(fn).parameters)
        assert not any("truth" in p.lower() or "held" in p.lower() for p in params)
    params = list(inspect.signature(w46.evaluate_pair_warped).parameters)
    assert not any("truth" in p.lower() or "held" in p.lower() for p in params)
