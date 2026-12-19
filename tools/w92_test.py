#!/usr/bin/env python3
"""W92 synthetic unit validation (evaluation only).

Preserves the W91 attribution tests BY REFERENCE (tools/w91_test.py
predicate/classification/edge/axis/finalization checks, unedited) and adds
hand-computed overlay-decision cases: the mirror below implements the
frozen W92 rule directly (nondegenerate face failing sum or majority ->
split exactly the corners with packed dot <= 0; passing faces untouched
even with a negative corner; degenerate faces untouched), and after a
split (dot := +1 at split corners) both predicates must pass.

Scratch under W92_TEST_SCRATCH (or the W92 diag root), retained.
Run: python tools/w92_test.py  (exit 0 = all pass)
"""

import os
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import w91_test as wt  # noqa: E402
from w92_analyze import expected_validation, scan_triangles  # noqa: E402

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAILURES.append(name)


def overlay_decide(dots):
    """Frozen W92 decision mirror. dots=None means degenerate."""
    if dots is None:
        return []
    agree = sum(1 for d in dots if d > 0.0)
    majority_fail = agree < 2
    sum_fail = not (sum(dots) > 0.0)
    if not majority_fail and not sum_fail:
        return []
    return [i for i, d in enumerate(dots) if d <= 0.0]


def after_fix_passes(dots):
    fixed = list(dots)
    for i in overlay_decide(dots):
        fixed[i] = 1.0
    return sum(1 for d in fixed if d > 0.0) >= 2 and sum(fixed) > 0.0


def overlay_tests():
    cases = [
        ("flat_pass", [1.0, 1.0, 1.0], []),
        ("majority_only", [-0.2, -0.2, 1.0], [0, 1]),
        ("sum_only", [-0.9, 0.2, 0.2], [0]),
        ("both_fail", [-0.8, -0.3, 0.5], [0, 1]),
        ("one_negative_but_passing_untouched", [-0.9, 1.0, 1.0], []),
        ("zero_dot_passing_face_untouched", [0.0, 1.0, 1.0], []),
        ("zero_dots_majority_fail", [0.0, 0.0, 1.0], [0, 1]),
        ("all_negative", [-1.0, -1.0, -1.0], [0, 1, 2]),
        ("degenerate", None, []),
        ("tiny_negative_majority_only", [-1e-7, -1e-7, 1.0], [0, 1]),
    ]
    for name, dots, expected in cases:
        got = overlay_decide(dots)
        check(f"overlay_{name}", got == expected, f"got={got} expected={expected}")
        if dots is not None and got:
            check(f"overlay_{name}_after_fix_passes", after_fix_passes(dots))


def scan_and_validation_tests():
    # 70 slots: all pass except slot 65 (sum fail, majority pass).
    pos = np.tile(np.array([(0.0, 0, 0), (2, 0, 0), (0, 2, 0)]), (70, 1, 1))
    nor = np.tile(np.array([(0.0, 0, 1)] * 3), (70, 1, 1))
    nor[65] = np.array([(0.4359, 0, -0.9), (0.9798, 0, 0.2), (0.9798, 0, 0.2)])
    # normalize the engineered row approximately (dots vs +Z geo are z comps)
    nor[65] = nor[65] / np.linalg.norm(nor[65], axis=1, keepdims=True)
    scan = scan_triangles(pos, nor)
    check("scan_slot65_sum_fail_majority_pass",
          bool(scan["sum"][65] <= 0.0) and bool(scan["agree"][65] >= 2),
          f"dots={scan['dots'][65]}")
    check("blind_spot_beyond_first64_ok", expected_validation(scan)["ok"] is True)
    nor[3] = nor[65]
    scan2 = scan_triangles(pos, nor)
    exp2 = expected_validation(scan2)
    check("validation_blames_first64_slot3",
          exp2 == {"ok": False,
                   "errors": ["triangle 3 winds against its vertex normals"]},
          str(exp2))
    # Degenerate slot is skipped by the validator expectation.
    pos3 = pos.copy()
    pos3[0] = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    nor3 = np.tile(np.array([(0.0, 0, -1)] * 3), (70, 1, 1))
    nor3[1:] = np.tile(np.array([(0.0, 0, 1)] * 3), (69, 1, 1))
    scan3 = scan_triangles(pos3, nor3)
    check("validation_skips_degenerate", expected_validation(scan3)["ok"] is True)


def main():
    scratch_env = os.environ.get("W92_TEST_SCRATCH")
    scratch = Path(scratch_env) if scratch_env else \
        Path("D:/ARCMesh/W92-diag-20261212/test-scratch")
    scratch = scratch / f"run-{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True, exist_ok=True)

    # Preserved W91 attribution tests, run by reference.
    wt.predicate_tests()
    wt.classify_tests()
    wt.edge_tests()
    wt.axis_fit_test()
    wt.finalization_tests(scratch)
    check("w91_preserved_tests_all_pass", not wt.FAILURES,
          f"w91 failures={wt.FAILURES}")

    overlay_tests()
    scan_and_validation_tests()
    print(f"W92TEST failures={FAILURES} w91failures={wt.FAILURES}")
    return 1 if FAILURES or wt.FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
