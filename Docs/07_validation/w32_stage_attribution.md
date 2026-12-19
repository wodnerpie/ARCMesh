# W32 stage attribution of thin-part recall loss and gap connectivity

Evaluation-only attribution (`tools/w32_stage_attribution.py`, tests
`tests/tools/test_w32_stage_attribution.py`). It reads retained W30/W31
artifacts only — it never reruns reconstruction, changes no gate/threshold,
and touches no production code. Evidence (frozen METHOD, SUMMARY, per-control
audits, supplementary sensitivity) lives under
`D:/ARCMesh/W32-stage-attribution-20261211/`.

## Why

W31's "90% downstream" (215/239 thin-gap misses in range in ≥1 view) does
not prove stereo eligibility or downstream failure, and its 32 vertices in
the air gap do not prove bridging. W32 traces every W31-protocol miss (and
covered control) through actual source selection, retained depth accuracy,
consistency, TSDF weight/sign and extraction, and checks gap connectivity
on the aligned mesh against the truth spheres.

## Headline findings (see evidence REPORT.md)

- Thin-gap misses by first proven loss: consistency rejection 115
  (exact-pixel proven; ≤167 under 3×3 accuracy sensitivity), sweep 62,
  refine 21, range 21, source selection 11, never-visible 3,
  fusion/extraction 6 labelled but **0 proven** (radius-1 field proxy is
  refuted by covered thin samples: 22/2761 satisfy it; ≤6 possible).
  Ordinary control: 0 misses, 2994/3000 with consistent-accurate traces.
- Consistency mechanism: insufficient agreement, not mismatch (globally
  627,747 vs 1,634 rejections thin-gap; median best agreement at the
  misses is 1 vs required 3; vote recomputation validated 237/244).
- Gap: 32 vertices and 56 slab-crossing triangles in the gap, but **no
  connected bridge** at 1×/2×voxel shell tolerance — fragments from both
  sides stop 3.3 mm (main side, comp 188) and 4.8 mm (small side, comp 88)
  short of the opposite shell, plus two floaters. Tau-tolerance "bridges"
  are artefacts of a 5 mm tolerance on a 6 mm gap.
- Extraction component pruning removed 0 components/faces on both controls.
- Recommended next fix (one, preregister separately): denominator-aware
  consistency (agreement over geometrically co-visible distinct-centre
  views, floor ≥2 distinct centres, mismatch veto), gated on region recall,
  gap crossings/connectivity at 2×voxel, and ordinary staying at 1.0.
  Upper-bound gain ≤173 samples (+5.8 pts) before field losses; proven
  exact-pixel subset 115 (+3.8 pts).

Reproduce: `python -m pytest tests/tools/test_w32_stage_attribution.py tests/tools/test_w31_geometry_audit.py -q` and
`python tools/w32_stage_attribution.py audit-w30 --w30-root D:/ARCMesh/W30-robust-depth-range-20261211 --w31-root D:/ARCMesh/W31-geometry-audit-20261211 --out-dir D:/ARCMesh/W32-stage-attribution-20261211 --samples 3000 --seed 12345 --tau-mm 5.0`.
