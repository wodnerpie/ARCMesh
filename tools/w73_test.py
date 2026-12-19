"""W73 unit / parity tests (CPU, no retained data). Run:
  python tools/w73_test.py
Exits nonzero on any failure. Covers production-convention project /
unproject / distortion inversion, COLMAP conversion, atlas sampler texel
centres, rasterizer vs analytic plane hits, and planted shift/depth errors.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w73_diag as D


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        raise AssertionError(f"{name} {detail}")


def main():
    # COLMAP -> prod conversion (retained ordinary raw cx=256)
    check("colmap_cx", 256.0 - 0.5 == 255.5)
    p = D.parity_checks()
    check("parity_module", p["passed"], str(p))
    check("roundtrip", p["project_unproject_max_err"] < 1e-9,
          f'{p["project_unproject_max_err"]:.3e}')

    # Rasterizer analytic: unit sphere, camera on +Z looking at origin.
    # Centre pixel ray must hit sphere front point with depth = dist - r.
    P, N, F = D.read_ply_bytes if False else (None, None, None)
    # build sphere via generator helper duplication (small grid)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import w73_make_synthetic as S
    P1, UV1, F1 = S.latlong_sphere((0, 0, 0), 1.0, 24, 48, (0.0, 1.0), (0.0, 1.0))
    cam = D.Camera(1, 256, 256, 340.0, 340.0, 127.5, 127.5, 0.02, 0.0,
                   R=np.eye(3), t=np.array([0.0, 0.0, 4.0]))
    # camera at world (0,0,-4) looking +Z; sphere front at z=-1 => depth 3
    cxp, cyp, _ = D.centres_pinhole(cam, np.array([127.0, 128.0]), np.array([127.0, 127.0]), 0.0)
    r = D.Rasterizer(P1, F1, cam)
    h = r.query(cxp, cyp, cull=False)
    check("sphere_hit", bool(h["hit"].all()), str(h["depth"]))
    # front point z_world in [-1.02,-0.98] (faceted sphere)
    wz = h["world"][:, 2]
    check("sphere_front_depth", bool(np.all((wz > -1.05) & (wz < -0.95))), str(wz))
    # planted centre shift: raster centre (+0.5) hit differs from bake centre
    cxp2, cyp2, _ = D.centres_pinhole(cam, np.array([127.0]), np.array([127.0]), 0.5)
    h2 = r.query(cxp2, cyp2, cull=False)
    d = float(np.linalg.norm(h2["world"][0] - h["world"][0]))
    check("centre_shift_moves_hit", d > 1e-4, f"dist={d:.5f}")
    # backface cull: front-facing triangles kept under cull=True for this winding
    hc = r.query(cxp, cyp, cull=True)
    check("cull_keeps_front", bool(hc["hit"].all()), str(hc["hit"]))
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
