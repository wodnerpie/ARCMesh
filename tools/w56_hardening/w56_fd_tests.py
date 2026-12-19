#!/usr/bin/env python3
"""Finite-difference audit of the W56 analytic gradients (pre-freeze).

For every prospective analytic field, the closed-form gradient used by
w56_audit.analytic_gradient is compared against central finite
differences of the independent Python field reimplementation
(w56_audit.field_value) at deterministic probe points. Also proves the
historical W55 Z-axis torus formula DISAGREES with finite differences of
the production Y-axis torus field (the frozen-auditor bug). Stdlib only.
Exit 0 iff every check passes.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w56_audit as A  # noqa: E402

failures = 0
checks = 0


def check(ok, label):
    global failures, checks
    checks += 1
    print(("PASS " if ok else "FAIL ") + label)
    if not ok:
        failures += 1


def fd_gradient(name, p, h=1e-6):
    out = []
    for k in range(3):
        pp = list(p); pp[k] += h
        pm = list(p); pm[k] -= h
        out.append((A.field_value(name, tuple(pp)) - A.field_value(name, tuple(pm))) / (2 * h))
    return tuple(out)


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def norm(v):
    s = 0.0
    for i in range(3):
        s += v[i] * v[i]
    return math.sqrt(s)


def unit(v):
    n = norm(v)
    return tuple(x / n for x in v)


def sphere_points(c, r):
    dirs = [(1, 0, 0), (0.3, -0.7, 0.2), (-0.5, 0.5, 0.7071), (0.1, 0.2, -0.97), (-0.8, -0.3, -0.52)]
    pts = []
    for d in dirs:
        u = unit(d)
        pts.append(tuple(c[k] + (r + 0.13) * u[k] for k in range(3)))
        pts.append(tuple(c[k] + (r - 0.21) * u[k] for k in range(3)))
    return pts


def torus_points(c, R, r):
    pts = []
    for th in (0.0, 0.7, 2.1, 4.0, 5.5):
        for ph in (0.0, 1.2, 3.5, 5.0):
            rad = R + (r + 0.09) * math.cos(ph)
            pts.append((c[0] + rad * math.cos(th),
                        c[1] + (r + 0.09) * math.sin(ph),
                        c[2] + rad * math.sin(th)))
    return pts


def check_field(name, points, label):
    worst = 1.0
    for p in points:
        g = A.analytic_gradient(name, p)
        fd = fd_gradient(name, p)
        if g is None or norm(fd) == 0.0:
            check(False, f"{label}: gradient undefined/zero at {p}")
            return
        c = cosine(g, fd)
        worst = min(worst, c)
    check(worst > 1 - 1e-7, f"{label}: analytic gradient == FD gradient (worst cosine={worst:.12f} over {len(points)} pts)")


def main():
    # Sphere fields (p1, p7, p8 share the formula).
    for name in ("p1_sphere", "p7_blockperm", "p8_flip_sphere"):
        kind, (c, r) = A.FIELDS[name]
        check_field(name, sphere_points(c, r), name)

    # Y-axis torus: analytic vs FD, plus the wrong Z-axis formula must fail.
    (c, R, r) = A.FIELDS["p2_torus_y"][1]
    pts = torus_points(c, R, r)
    check_field("p2_torus_y", pts, "p2_torus_y (Y-axis)")

    def zaxis_gradient(cen):
        # The frozen W55 auditor formula (Z-axis torus): ring in XY plane.
        u = math.atan2(cen[1] - c[1], cen[0] - c[0])
        cc = (c[0] + R * math.cos(u), c[1] + R * math.sin(u), c[2])
        return tuple(cen[k] - cc[k] for k in range(3))

    zcos = [cosine(zaxis_gradient(p), fd_gradient("p2_torus_y", p)) for p in pts]
    agree = sum(1 for v in zcos if v > 1 - 1e-7)
    check(agree < len(pts) // 2,
          f"p2_torus_y: Z-axis (W55 auditor) formula disagrees with FD ({agree}/{len(pts)} agree)")

    # Production-field spot values: Y-axis formula is the one in
    # src/geometry/analytic_field.cpp (radial from x/z, height along y).
    p = pts[3]
    yval = A.field_value("p2_torus_y", p)
    rho_y = math.hypot(p[0] - c[0], p[2] - c[2]) - R
    y_ref = math.hypot(rho_y, p[1] - c[1]) - r
    check(abs(yval - y_ref) < 1e-12, "p2_torus_y: field_value matches Y-axis production formula")

    # Cavity: outer points (r>0.62) and inner points (r<0.62), away from ridge.
    (cc, ro, ri) = A.FIELDS["p3_cavity"][1]
    pts = []
    for d in [(1, 0, 0), (0.4, 0.8, -0.44), (-0.6, -0.75, 0.28)]:
        u = unit(d)
        pts.append(tuple(cc[k] + 0.95 * u[k] for k in range(3)))
        pts.append(tuple(cc[k] + 0.30 * u[k] for k in range(3)))
    check_field("p3_cavity", pts, "p3_cavity")

    # Sheet / gap sheet.
    pts = [(0.3, -0.4, 0.3 * (0.09 + 0.16) + 0.05), (-0.5, 0.2, 0.0), (0.0, 0.0, 0.4), (0.55, 0.45, -0.2)]
    check_field("p4_open_sheet", pts, "p4_open_sheet")
    check_field("p5_gap_sheet", pts, "p5_gap_sheet")

    # Two spheres: points near each surface (min() switch far away).
    (c1, r1), (c2, r2) = A.FIELDS["p6_small_piece"][1]
    pts = sphere_points(c1, r1)[:4] + sphere_points(c2, r2)[:4]
    check_field("p6_small_piece", pts, "p6_small_piece")

    print(f"checks={checks} failures={failures}")
    print("ALL PASS" if failures == 0 else "FAILURES")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
