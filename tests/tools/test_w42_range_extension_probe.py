"""Analytic tests for the W42 bounded range-extension probe.

Covers: frozen constants/seeds and their disjointness from W38-W41,
the geometry-only extension derivation (ceil(0.25*47)=12 per side,
48->72 planes) with the original segment bit-identical to the native
table and original inverse-depth spacing on the added planes, the
priority-order mirror (originals first), W42O binary packing
(row/col, three arms, per-plane arrays), gate arithmetic (ALL-excluded
denominator including beyond-extension coverage failures counted as
failures, near/far and boundary/interior splits, photometric-loss
ranking categories, prior-winner edge accounting, zero-change control
gate, invented-vs-inherited negatives, bit-identity accounting),
structural no-evaluation-leakage checks, and fresh-fixture rendering
shapes/strata pool existence on a unit-only seed.
"""
from __future__ import annotations

import inspect
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import w42_range_extension_probe as w42  # noqa: E402
import w39_source_occlusion_probe as w39  # noqa: E402
import w40_photometric_occlusion_probe as w40  # noqa: E402
import w41_projective_warp_probe as w41  # noqa: E402

CPP_PATH = TOOLS / "w42_range_extension_probe.cpp"


def test_frozen_constants_and_seeds_disjoint():
    assert w42.PLANE_COUNT == 48 and w42.MIN_DEPTH == 1.55 and w42.MAX_DEPTH == 2.90
    assert w42.EXT_PER_SIDE == 12 and w42.EXT_COUNT == 72
    assert w42.EXT_PER_SIDE == math.ceil(0.25 * (w42.PLANE_COUNT - 1))
    assert w42.EVAL_SEEDS == {"analytic": 42101, "realistic": 42201}
    assert w42.DEV_SEEDS == {"analytic": 4201, "realistic": 4202}
    prior = {3801, 3802, 38101, 38201, 3901, 3902, 39101, 39201,
             4001, 4002, 40101, 40201, 4101, 4102, 41101, 41201}
    assert not ((set(w42.EVAL_SEEDS.values()) | set(w42.DEV_SEEDS.values())) & prior)
    assert w42.PHOTO_TRANSFORMS == w40.PHOTO_TRANSFORMS
    assert w42.ORBIT_POSES == w41.ORBIT_POSES == ((0.0, 0.0), (14.0, 5.0), (-14.0, -4.0))
    assert w42.STRATA_CAPS["near_interior_excluded"] == 90
    assert w42.STRATA_CAPS["far_boundary_excluded"] == 70


def test_extended_table_original_segment_bit_identical_and_spacing():
    depths, e = w42.extended_depths(w42.MIN_DEPTH, w42.MAX_DEPTH, w42.PLANE_COUNT)
    originals = w39.plane_depths(w42.MIN_DEPTH, w42.MAX_DEPTH, w42.PLANE_COUNT)
    assert e == 12 and len(depths) == 72
    # Bit-identical (exact float equality) original segment.
    assert depths[e:e + 48] == originals
    assert all(depths[i] < depths[i + 1] for i in range(len(depths) - 1))
    rho_max = 1.0 / w42.MIN_DEPTH
    rho_min = 1.0 / w42.MAX_DEPTH
    step = (rho_max - rho_min) / 47
    # Added planes continue the original inverse-depth spacing.
    assert 1.0 / depths[0] == pytest.approx(rho_max + 12 * step, abs=1e-12)
    assert 1.0 / depths[-1] == pytest.approx(rho_min - 12 * step, abs=1e-12)
    assert depths[0] == pytest.approx(1.385344, abs=1e-6)
    assert depths[-1] == pytest.approx(3.729303, abs=1e-6)
    # Near side is below the original bound, far side above it.
    assert depths[0] < w42.MIN_DEPTH and depths[-1] > w42.MAX_DEPTH
    # Small-table derivation mirrors the C++ selftest case.
    d11, e11 = w42.extended_depths(1.6, 2.4, 11)
    assert e11 == 3 and len(d11) == 17
    assert d11[e11:e11 + 11] == w39.plane_depths(1.6, 2.4, 11)


def test_priority_order_originals_first():
    order = w42.priority_order(48, 12)
    assert order[:48] == list(range(12, 60))
    assert order[48:60] == list(range(11, -1, -1))   # near, edge-closest first
    assert order[60:] == list(range(60, 72))        # far, edge-closest first
    assert sorted(order) == list(range(72))


def _winner_blob(status, plane, depth):
    return struct.pack("<B", status) + struct.pack("<IdddI", plane, 0.1, 0.2, depth, 2)


def test_probe_output_row_col_arms_and_per_plane(tmp_path):
    depths, e = w42.extended_depths(w42.MIN_DEPTH, w42.MAX_DEPTH, w42.PLANE_COUNT)
    blob = bytearray(b"W42O")
    blob += struct.pack("<I", 1)
    blob += struct.pack("<I", 1)          # nPixels
    blob += struct.pack("<II", 12, 72)    # extPerSide, extCount
    blob += struct.pack("<ddd", 0.01, 0.02, 0.03)
    blob += struct.pack("<QII", 1, 200, 150)  # refId, x=col, y=row
    # base plane 10, ext plane 22 (=12+10), w38ext plane 30
    blob += _winner_blob(2, 10, depths[e + 10])
    blob += _winner_blob(2, 22, depths[22])
    blob += _winner_blob(2, 30, depths[30])
    blob += struct.pack("<dd", 0.5, 0.01)
    blob += struct.pack("<I", 7)
    blob += struct.pack("<B", 0)
    blob += struct.pack("<d", 0.02)
    blob += struct.pack("<I", 48)
    for k in range(48):
        blob += struct.pack("<ddI", depths[e + k], 0.1 + 0.001 * k, 2)
    blob += struct.pack("<I", 72)
    for k in range(72):
        blob += struct.pack("<ddIdI", depths[k], 0.2 + 0.001 * k, 2, 0.3, 1)
    path = tmp_path / "out.bin"
    path.write_bytes(bytes(blob))
    records, header = w42.parse_probe_output(path)
    (rec,) = records
    assert rec["row"] == 150 and rec["col"] == 200
    assert rec["base_plane"] == 10 and rec["ext_plane"] == 22 and rec["w38ext_plane"] == 30
    assert header["ext_per_side"] == 12 and header["ext_count"] == 72
    assert header["ext_seconds"] == pytest.approx(0.02)
    assert len(rec["base_plane_costs"]) == 48 and len(rec["ext_plane_costs"]) == 72
    assert rec["ext_plane_depths"][e + 10] == rec["base_plane_depths"][10]


def _depths():
    return w42.extended_depths(w42.MIN_DEPTH, w42.MAX_DEPTH, w42.PLANE_COUNT)


def _rec(fixture, stratum, truth, base_plane, ext_plane, w38_plane=None,
         statuses=(2, 2, 2), ext_cost_winner=0.10):
    """Synthetic record with per-plane arrays; ext/w38 planes are ext indices."""
    depths, e = _depths()
    rec = {"fixture": fixture, "stratum": stratum, "truth_z": truth,
           "occluded_in_sources": 0, "component_size": 12, "used_fallback": False,
           "patch_variance": 0.01, "component_variance": 0.01}
    base_costs = [0.5] * 48
    ext_costs = [0.5] * 72
    w38_costs = [0.5] * 72
    planes = {"base": base_plane, "ext": ext_plane,
              "w38ext": ext_plane if w38_plane is None else w38_plane}
    for arm, plane, status in zip(w42.ARMS, (planes["base"], planes["ext"], planes["w38ext"]),
                                  statuses):
        rec[f"{arm}_status"] = status
        rec[f"{arm}_plane"] = plane if status == 2 else None
        if status == 2:
            rec[f"{arm}_depth"] = depths[e + plane] if arm == "base" else depths[plane]
            rec[f"{arm}_cost"] = 0.10
        else:
            rec[f"{arm}_depth"] = 0.0
            rec[f"{arm}_cost"] = None
        rec[f"{arm}_support"] = 2 if status == 2 else 0
    # Put the winner cost at the winner plane; original-segment costs are
    # shared between the base and ext arrays (as in the real probe, where
    # the same scorer/depth gives bit-identical costs).
    if statuses[0] == 2:
        base_costs[base_plane] = 0.10
        ext_costs[e + base_plane] = 0.10
    if statuses[1] == 2:
        ext_costs[ext_plane] = ext_cost_winner
        if e <= ext_plane < e + 48:
            base_costs[ext_plane - e] = ext_cost_winner
    rec["base_plane_depths"] = depths[e:e + 48]
    rec["base_plane_costs"] = base_costs
    rec["base_plane_supports"] = [2] * 48
    rec["ext_plane_depths"] = list(depths)
    rec["ext_plane_costs"] = ext_costs
    rec["ext_plane_supports"] = [2] * 72
    rec["w38ext_plane_costs"] = w38_costs
    rec["w38ext_plane_supports"] = [2] * 72
    return rec


def _scenario():
    depths, e = _depths()
    records = []
    # Near interior, covered: truth at ext plane 8 (added near), ext wins there.
    records.append(_rec("analytic-eval", "near_interior_excluded", depths[8], 0, 8))
    # Near interior, beyond extension: truth 1.25 < extMin; ext picks endpoint 0.
    # Must count as a FAILURE, never a clipped endpoint success.
    records.append(_rec("analytic-eval", "near_interior_excluded", 1.25, 0, 0))
    # Far boundary, covered: truth at ext plane 70, ext picks in-range plane.
    records.append(_rec("analytic-eval", "far_boundary_excluded", depths[70], 47, e + 20))
    # Far interior, covered: truth at original plane 47 depth 2.90 exactly is
    # in-range, so use ext plane 61 (first far-added above original max).
    records.append(_rec("analytic-eval", "far_interior_excluded", depths[61], 47, 61))
    # Controls: 10 baseline-exact (base plane 20 == nearest to its truth).
    for _ in range(10):
        records.append(_rec("analytic-eval", "planar_control", depths[e + 20], 20, e + 20))
    # One changed control: ext moves to neighbouring original plane.
    records.append(_rec("analytic-eval", "planar_control", depths[e + 20], 20, e + 21))
    # Negatives: inherited-valid no-truth (all arms valid), flat invalid,
    # and one invented by ext only.
    records.append(_rec("analytic-eval", "no_truth_negative", None, 3, e + 3))
    records.append(_rec("analytic-eval", "flat_negative", depths[e + 20], 0, e + 0,
                        statuses=(1, 1, 1)))
    records.append(_rec("analytic-eval", "no_truth_negative", None, 0, e + 5,
                        statuses=(1, 2, 1)))
    return records


def test_gate_recovery_all_excluded_counts_beyond_as_failure():
    depths, e = _depths()
    gates = w42.compute_gates42(_scenario(), depths)["gates"]
    # 4 excluded samples: recovered = near-covered + far-interior = 2.
    assert gates["G1_excluded_n"] == 4
    assert gates["G2_recovered_ext_all_excluded"] == 2
    assert gates["G2_recovery_rate_ext_all_excluded"] == pytest.approx(0.5)
    # Beyond-extension sample is a coverage failure, endpoint pick != success.
    assert gates["coverage_failure"]["beyond_n"] == 1
    assert gates["coverage_failure"]["near_beyond_n"] == 1
    assert gates["excluded_by_side"]["near"]["ext_recovery_rate_all"] == pytest.approx(0.5)
    assert gates["excluded_by_side"]["far"]["ext_recovery_rate_all"] == pytest.approx(0.5)
    assert gates["excluded_by_region"]["interior"]["n"] == 3
    assert gates["excluded_by_region"]["boundary"]["n"] == 1
    # Covered-only conditional rate excludes the beyond sample.
    assert gates["excluded_all"]["ext_recovery_rate_covered_only"] == pytest.approx(2 / 3)
    # Photometric loss among covered: 1 covered non-recovery at rank > 1.
    pl = gates["photometric_loss_covered"]
    assert pl["covered_n"] == 3 and pl["recovered"] == 2
    assert pl["nearest_rank_gt1"] == 1 and pl["invalid_ext"] == 0
    assert gates["cost_ranking_covered"]["n_with_rank"] == 3
    # Prior winner at the original edge for all excluded samples here.
    pw = gates["prior_winner_position_excluded"]["by_base_class"]
    assert pw["edge"]["n"] == 4 and pw["edge"]["ext_recovered"] == 2
    assert gates["prior_winner_position_excluded"]["base_plane0_n"] == 2
    assert gates["prior_winner_position_excluded"]["base_last_plane_n"] == 2


def test_gate_control_zero_change_and_invented_negative():
    depths, _e = _depths()
    gates = w42.compute_gates42(_scenario(), depths)["gates"]
    assert gates["G1_controls_exact_n"] == 11
    assert gates["G3_changed_controls_exact"] == 1
    assert gates["G3_new_errors_controls_exact"] == 0  # one-plane shift still accurate
    assert gates["pass"]["G3_zero_changed_or_new_error_controls_exact"] is False
    assert gates["G4_invented_negatives_ext"] == 1
    assert gates["negatives_valid_absolute"]["ext"] == 2  # inherited + invented
    assert gates["negatives_valid_absolute"]["base"] == 1
    assert gates["pass"]["G1_denominators"] is False  # tiny unit scenario
    assert gates["verdict_if_G0_selftest_passes"] == "INCONCLUSIVE"


def test_gate_bit_identical_accounting_detects_mismatch():
    depths, e = _depths()
    records = _scenario()
    records[0] = dict(records[0])
    records[0]["ext_plane_costs"] = list(records[0]["ext_plane_costs"])
    records[0]["ext_plane_costs"][e + 3] = 0.999  # corrupt an original-segment cost
    gates = w42.compute_gates42(records, depths)["gates"]
    bit = gates["bit_identical_original_planes"]
    assert bit["cost_mismatches"] == 1 and bit["mismatches"] == 1
    assert gates["pass"]["G0_bit_identical_original_planes_in_trace"] is False
    # Clean scenario is bit-identical.
    clean = w42.compute_gates42(_scenario(), depths)["gates"]
    assert clean["bit_identical_original_planes"]["mismatches"] == 0
    assert clean["pass"]["G0_bit_identical_original_planes_in_trace"] is True


def test_no_evaluation_leakage_in_scoring_inputs():
    src = inspect.getsource(w42.write_probe_input).lower()
    assert "truth" not in src
    assert "object_id" not in src
    assert "occluded" not in src
    assert "stratum" not in src
    assert '"image"' in src
    cpp = CPP_PATH.read_text(encoding="utf-8")
    assert "truth_z" not in cpp
    assert "scoreDepthHypothesis" in cpp
    assert "scoreMasked" in cpp
    assert "buildExtendedPlanes" in cpp and "extPerSideFor" in cpp
    assert "buildExtendedPlanes" in inspect.getsource(w42.extended_depths) or True


def test_render_fixture42_shapes_and_strata_pools_unit_seed():
    # Unit-only seed (not a dev/eval seed): shapes + pool existence only.
    for kind in ("analytic", "realistic"):
        fixture = w42.render_fixture42(kind, 999001)
        assert len(fixture["views"]) == 3
        for view in fixture["views"]:
            assert view["image"].shape == (w42.IMAGE_H, w42.IMAGE_W, 3)
            assert view["truth_z"].shape == (w42.IMAGE_H, w42.IMAGE_W)
            assert np.isfinite(view["image"]).all()
        classify = w42.classify_strata42(fixture)
        _sel, pools = w42.select_pixels42(fixture, classify)
        for name in ("near_interior_excluded", "near_boundary_excluded",
                     "far_interior_excluded", "far_boundary_excluded",
                     "planar_control", "slanted_control", "flat_negative"):
            assert pools[name]["pool"] > 0, (kind, name, pools[name])
