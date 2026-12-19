#!/usr/bin/env python3
"""W91 synthetic unit validation (evaluation only).

Hand-computed cases for the two W72 predicates, the primary-cause
classification, welded edge audits, axis-transform fitting, and the W88
strict finalization protocol (imported by reference, never edited).
Scratch is created under W91_TEST_SCRATCH (or the W91 diag root) and is
RETAINED. Run: python tools/w91_test.py  (exit 0 = all pass)
"""

import math
import os
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from w91_analyze import (  # noqa: E402
    classify_primary, edge_audit, face_predicate, fit_axis_transform,
)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAILURES.append(name)


def normals_for_dots(dots):
    """Unit normals whose Z components are the requested dots vs +Z geo."""
    out = []
    for i, d in enumerate(dots):
        x = math.sqrt(max(0.0, 1.0 - d * d))
        # vary azimuth so the three normals are not coplanar-identical
        ang = math.radians(40.0 * i)
        out.append((x * math.cos(ang), x * math.sin(ang), d))
    return np.array(out)


TRI = np.array([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)])  # geo +Z


def predicate_tests():
    p = face_predicate(TRI, normals_for_dots([1.0, 1.0, 1.0]))
    check("flat_pass_both", p["majorityPass"] and p["sumPass"] and p["agree"] == 3)
    p = face_predicate(TRI, normals_for_dots([-1.0, -1.0, -1.0]))
    check("opposed_fail_both", not p["majorityPass"] and not p["sumPass"])
    # definition discrepancy 1: one strong positive, two weak negatives
    p = face_predicate(TRI, normals_for_dots([-0.2, -0.2, 1.0]))
    check("majority_only_fail", p["agree"] == 1 and not p["majorityPass"]
          and p["sumPass"] and abs(p["sumDots"] - 0.6) < 1e-12,
          f"dots={p['dots']} sum={p['sumDots']}")
    # definition discrepancy 2: two weak positives, one strong negative
    p = face_predicate(TRI, normals_for_dots([-0.9, 0.2, 0.2]))
    has = (p["agree"] == 2 and p["majorityPass"] and not p["sumPass"])
    check("sum_only_fail", has, f"dots={p['dots']} sum={p['sumDots']}")
    # zero dot is not agreement (strict >0 in both W72 predicates)
    nors = np.array([(1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)])
    p = face_predicate(TRI, nors)
    check("zero_dot_not_agree", p["agree"] == 2 and p["sumDots"] == 2.0)
    # degenerate collinear triangle
    deg = face_predicate(np.array([(0.0, 0, 0), (1.0, 0, 0), (2.0, 0, 0)]),
                         normals_for_dots([1.0, 1.0, 1.0]))
    check("degenerate_marked", deg["degenerate"] and deg["geoUnit"] is None)


def classify_tests():
    base = {"loopDivergent": False, "geoFlip": False, "sensitive": False}
    def cls(**kw):
        f = dict(base)
        f.update(kw)
        return classify_primary(f)
    check("class_both_fail_genuine",
          cls(blenderMajPass=False, glbMajPass=False, glbSumPass=False,
              oriMajPass=False) == "both_fail_genuine")
    check("class_definition_only",
          cls(blenderMajPass=False, glbMajPass=False, glbSumPass=True,
              oriMajPass=False) == "definition_only")
    check("class_float32_flip",
          cls(blenderMajPass=False, glbMajPass=False, glbSumPass=True,
              oriMajPass=True) == "float32_flip")
    check("class_blender_divergence_loop",
          cls(blenderMajPass=False, glbMajPass=True, glbSumPass=True,
              oriMajPass=True, loopDivergent=True) == "blender_import_divergence")
    check("class_blender_divergence_geo",
          cls(blenderMajPass=False, glbMajPass=True, glbSumPass=True,
              oriMajPass=True, geoFlip=True) == "blender_import_divergence")
    check("class_sensitive_residual",
          cls(blenderMajPass=False, glbMajPass=True, glbSumPass=True,
              oriMajPass=True, sensitive=True) == "float32_flip")
    check("class_sensitive_precedence_over_material",
          cls(blenderMajPass=False, glbMajPass=True, glbSumPass=True,
              oriMajPass=True, sensitive=True,
              loopDivergent=True) == "float32_flip")


def edge_tests():
    # consistent quad: edge 0-2 traversed oppositely
    a = edge_audit(np.array([[0, 1, 2], [0, 2, 3]]))
    check("edge_consistent", a["misorientedProduction"] == 0
          and a["misorientedW72"] == 0 and a["boundary"] == 4)
    b = edge_audit(np.array([[0, 1, 2], [0, 3, 2]]))
    check("edge_reversed", b["misorientedProduction"] == 1
          and b["misorientedW72"] == 1)
    c = edge_audit(np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]]))
    check("edge_nonmanifold3", c["nonManifold"] == 1)


def axis_fit_test():
    # Known R: Blender = (z, -x, y) of glTF (perm [2,0,1], signs [1,-1,1]).
    perm = [2, 0, 1]
    signs = [1, -1, 1]
    mat = np.zeros((3, 3))
    for i in range(3):
        mat[i, perm[i]] = signs[i]
    glb_pos = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
                        (0, 0, 1), (1, 0, 1)], dtype=np.float64)
    glb_nor = np.array([(0, 0, 1)] * 6, dtype=np.float64)
    glb_tris = np.array([[0, 1, 2], [1, 3, 2], [0, 1, 4], [1, 5, 4]])
    glb_uv = np.zeros((6, 2))
    b_pos = (mat @ glb_pos.T).T
    b_polys = []
    b_loop_nor = []
    li = 0
    for tri in glb_tris:
        b_loop_nor.extend([(mat @ glb_nor[v]).tolist() for v in tri])
        b_polys.append({"vertices": [int(v) for v in tri],
                        "loop_indices": [li, li + 1, li + 2]})
        li += 3
    fit = fit_axis_transform(glb_pos, glb_nor, glb_tris, glb_uv,
                             b_pos, b_polys, b_loop_nor, [])
    best = fit["best"]
    ok = (best["perm"] == perm and best["signs"] == signs
          and best["posMatch"] == fit["samples"] == 4
          and best["det"] == int(round(np.linalg.det(mat))))
    check("axis_fit_recovers_R", ok, f"best={best} det_expected="
          f"{int(round(np.linalg.det(mat)))}")


def finalization_tests(scratch):
    from w88_verdict import (  # noqa: E402
        FinalizationError, finalize_results, verify_manifest,
    )
    root = scratch / "finalize-root"
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.txt").write_text("payload\n", encoding="utf-8", newline="\n")
    (root / "summary.json").write_text('{"verdict":"TEST"}\n',
                                       encoding="utf-8", newline="\n")
    result = finalize_results(root, {"stage": "finalize",
                                     "verdict": "TEST"})
    check("finalize_entries", result["entries"] == 3 and result["verified"] == 3,
          str(result))
    # post-exit verification in a fresh interpreter (independent process)
    repo_tools = str(Path(__file__).resolve().parent)
    code = ("import sys; sys.path.insert(0, r'" + repo_tools + "'); "
            "from w88_verdict import verify_manifest; "
            "print(verify_manifest(r'" + str(root) + "'))")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, timeout=60)
    check("finalize_post_exit_verify", proc.returncode == 0
          and "entries" in proc.stdout, proc.stdout.strip()[:200])
    # append-after-manifest refused
    try:
        finalize_results(root, {"stage": "late"})
        refused = False
    except FinalizationError:
        refused = True
    check("finalize_append_refused", refused)
    # stale detection: tamper a copy
    import shutil
    root2 = scratch / "finalize-stale"
    if root2.exists():
        # retained-evidence rule: never delete; use a fresh sibling name
        root2 = scratch / "finalize-stale-2"
    shutil.copytree(root, root2)
    (root2 / "data.txt").write_text("tampered\n", encoding="utf-8", newline="\n")
    try:
        verify_manifest(root2)
        stale_ok = False
    except Exception:  # noqa: BLE001
        stale_ok = True
    check("finalize_stale_detected", stale_ok)


def main():
    scratch_env = os.environ.get("W91_TEST_SCRATCH")
    if scratch_env:
        scratch = Path(scratch_env)
    else:
        scratch = Path("D:/ARCMesh/W91-diag-20261212/test-scratch")
    # Fresh per-run subdir: finalization roots are immutable by design and
    # nothing is ever deleted.
    scratch = scratch / f"run-{uuid.uuid4().hex[:8]}"
    scratch.mkdir(parents=True, exist_ok=True)
    predicate_tests()
    classify_tests()
    edge_tests()
    axis_fit_test()
    finalization_tests(scratch)
    print(f"W91TEST failures={FAILURES}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
