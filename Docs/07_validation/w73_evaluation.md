# W73 CPU-only evaluation diagnostic: why ~15 dB texture-only holdout?

Discriminates sampling/aliasing vs coherent pose/mesh misregistration vs
atlas/export loss (including the production raster pixel-centre convention)
for the W72 retained synthetic captures, on bake views only, with fresh
synthetic roundtrips through identical code paths. Protocol frozen in
`Docs/07_validation/w73_preregistration.md` (file SHA-256
`9ff473e9a70ee3bcc64d803c6c40d01a21a3be8fcb3f65508fdd6b6a6be406f6`, bound in
`D:/ARCMesh/W73-diag-20261212/PREREGISTRATION.json`,
SHA-256 `76febfdada7644738c16f422488893658d6deb31057bbf5f9f035f7bd14a93aa`,
77 files) before any retained RGB scoring. Single prospective run, no tuning
or retries; exit 0, classification reported either way.

**Verdict: the production raster centre (+0.5 px vs the bake integer centre)
is a material, measured contributor on both captures (+72% MAE ordinary,
+51% thin-gap, exported; +28% reproduced on exact synthetic). Ordinary's
remaining direct error is consistent with sampling/aliasing at matched
gradient (frozen rule satisfied). Thin-gap retains a diffuse direct residual
~3.6x synthetic-exact under bake-like incidence that is NOT explained by
aliasing bins and shows NO coherent patch offsets at the frozen criteria —
pose vs mesh is not identifiable from this design. Identity/parity are exact
(analytic conventions correct in the bake convention).**

Compliance: new files only (`tools/w73_*`, this report, preregistration);
no prior/production file edited; nothing deleted; no commits/pushes/
installs/downloads; CPU only (pure Python/numpy/PIL/scipy); no GPU, no
reconstruction, no new bake on retained inputs, no W72 held-out rescoring.
All storage under `D:/ARCMesh/W73-diag-20261212/` (TEMP/TMP `work/tmp`, cwd =
W73 root for evaluator launches). No held-out image
(ordinary view-005/013/021, thin-gap view-006/017/027) was opened; bake
membership = model names minus those six. No background shells, subagents or
user questions.

## Denominators (matched, deterministic interior set)

Stride-4 grid (127x127 = 16,129 candidates/view) filtered to barycentric
margin >= 0.10 + neighbour depth/component/normal consistency:

| capture | views | candidates | interior | identity n | direct n | bakevis n | exported_prod n | centre0 n |
|---|---|---|---|---|---|---|---|---|
| ordinary | 21 | 338,709 | 3,483 (1.03%) | 3,483 | 13,882 | 13,724 | 3,483 | 3,483 |
| thin-gap | 29 | 467,741 | 12,378 (2.65%) | 12,378 | 45,245 | 39,958 | 11,621 | 11,650 |
| synthetic exact | 12 | 193,548 | 31,823 (16.4%) | 31,823 | 97,605 | 81,213 | 31,823 | 31,823 |

Offset pairs with >= 8 patches: ordinary 31/84, thin-gap 109/116, synthetic
48/48 per case. Thin-gap second component (small part, 3,266 F) yielded zero
surviving interior direct samples (empty stratum, reported not filled).

## Pooled results (encoded-sRGB RGB MAE / PSNR dB)

| path | synthetic exact | synthetic pose* | synthetic mesh* | ordinary | thin-gap |
|---|---|---|---|---|---|
| identity | 0.0000 / 292 | 0.0000 | 0.0000 | 0.0000 (4e-15) | 0.0000 (4e-15) |
| direct (single-source, level 0) | 0.0341 / 21.6 | 0.0641 / 17.6 | 0.0736 / 16.0 | 0.0487 / 21.7 | 0.0712 / 18.1 |
| direct + bake incidence >= 0.15 | 0.0150 / 28.4 | 0.0379 / 22.1 | 0.0312 / 23.1 | 0.0470 / 22.1 | 0.0537 / 20.5 |
| exported production (+0.5, cull on) | 0.0239 / 25.2 | 0.0298 | 0.0275 | 0.0955 / 16.4 | 0.0676 / 18.8 |
| exported centre 0 (bake centre) | 0.0187 / 27.1 | 0.0270 | 0.0244 | 0.0556 / 21.2 | 0.0449 / 22.5 |

\* synthetic pose/mesh cases perturb the diagnostic inputs only (per-view
~1 px pose residuals; normal displacement `0.006*sin(4x+3y)*cos(3z-1)+0.003`);
images remain true-rendered. Same-surface fraction (exported depth within
0.5% of PLY hit): 1.0 synthetic and ordinary (cull-on == cull-off exactly on
ordinary interior), 0.997+ thin-gap view 0.

## Hypothesis outcomes under the frozen rules

- **H6 analytic/distortion error — rejected.** Parity passed (project/
  unproject max err 3.5e-15, planted shift/depth recovered); identity MAE
  ~4e-15 both captures (bake convention exact). No radius cliff (thin-gap
  radius bins 0.065 / 0.080; ordinary all interior samples < 100 px radius).
- **H5 raster centre — supported both captures.** Centre effect
  (exported +0.5 vs centre 0, cull on): synthetic exact +27.7%
  (0.0187 -> 0.0239, planted +0.5 reproduced), ordinary +71.7%
  (0.0556 -> 0.0955), thin-gap +50.6% (0.0449 -> 0.0676). Exported patch
  median delta is (0,0) in all bundles; pooled centre0-vs-prod patch MAEs
  agree (ordinary 0.0547 vs 0.0936; thin-gap 0.0425 vs 0.0652).
- **H2/H3 coherent pose/mesh misregistration — not supported retained.**
  Coherent-pair fraction (split-half agreement <= 1 px, CV MAE cut >= 15%,
  beats matched random by >= 10 pts): ordinary 0.00 (0/31 pairs, median CV
  reduction 0.0), thin-gap 0.018 (2/109, median 0.0), vs synthetic planted
  pose 0.60 / mesh 0.69 (median CV reductions 0.25 / 0.30) and exact 0.00 —
  the test is sensitive at the planted ~1 px scale and retained pairs do not
  fire. Median patch offsets are (0,0) retained (patch-std medians 0.0
  ordinary, 0.46 thin-gap; synthetic pose 0.82, mesh 0.90).
- **H1 sampling/aliasing — sufficient for ordinary, insufficient for
  thin-gap.** Gradient-matched direct MAE ratios retained/synthetic-exact:
  ordinary bins [<0.01, 0.01-0.03, 0.03-0.08, >0.08] = [3.46 (abs 0.0027,
  negligible), 1.48, 1.15, 0.96], coverage 0.824 >= 0.80 with incoherent
  offsets — frozen sampling flag true; the dominant bin (>0.08, 8,893 of
  13,882 samples) matches synthetic aliasing 0.0693 vs 0.0724 almost exactly.
  Thin-gap ratios = [21.8 (abs 0.0172 vs synthetic 0.0008), 2.92, 2.34,
  1.37], coverage 0.595 — flag false. Thin-gap is elevated in every matched
  bin: footprint 0.5-1 px 0.0631 vs 0.0158 (4.0x), 1-2 px 0.0413 vs 0.0098
  (4.2x), incidence >= 0.7: 0.0334 vs 0.0097 (3.4x). Under bake-like
  incidence thin-gap direct (0.0537) and ordinary direct (0.0470) both sit
  ~3.1-3.6x above synthetic exact (0.0150) — a real residual beyond smooth-
  surface aliasing, but patch-incoherent at 32 px/integer-px resolution
  (subpixel jitter, marching-cubes surface roughness, and level-0
  single-source sampling vs production pyramid/multi-view bake are
  indistinguishable here).
- **H4 atlas bottleneck — ordinary flag fires but decomposes to H5.**
  Matched exported/direct ratio 1.96 ordinary (>= 1.5 flag), yet at centre 0
  the ratio is 0.0556/0.0487 = 1.14: ~85% of the exported-over-direct gap is
  the centre convention, not atlas sampling. Thin-gap ratio 0.99 (exported
  bake output beats single-source direct; centre0 exported 0.0449 beats even
  bakevis direct 0.0537).

Context vs W72 held-out (different quantity: interior bake-self-included RGB
vs all-covered held-out luminance): exported production sits at 16.4/18.8 dB
here vs W72 held-out 15.0/15.3 dB; centre0 alone predicts +4.8/+3.7 dB on
this path. The centre fix does not by itself reach 30 dB — the thin-gap
direct residual remains the second term.

## Identifiability, limitations

- **Pose vs mesh: not identifiable.** Retained offsets fire on neither
  signature; synthetic pose vs mesh patch dispersions (0.82 vs 0.90) and
  coherent fractions (0.60 vs 0.69) do not separate, so even a sub-resolution
  residual cannot be attributed to pose or mesh by this design.
- Bake-view self-inclusion: retained mesh/cameras derive from these same
  bake RGBs (dense fusion), so direct consistency is optimistic vs held-out
  views and bounds nothing absolutely. No ground truth exists retained-side.
- Interior-only denominators (1.0%/2.6% of candidates retained) exclude
  silhouettes/edges that dominate part of W72's held-out error
  (covered-on-black was only ~3%/0.5% there, so this is a bounded caveat).
- Direct sampling is single-source level-0 sRGB; production bake blends
  <= 3 pyramid-level samples with disagreement rejection — W73 direct is a
  pessimistic stand-in for bake quality (exported path is the bake product).
- Correction to a W72 aside, verified here from allowlist PLYs only: both
  meshes are outward-wound (~98% faces outward vs centroid); ordinary's
  negative signed volume is an origin artefact of an open mesh, not inward
  winding. W73 used volume sign for geometric orientation, so ordinary
  geometric-incidence strata are sign-flipped (all in bin 0, unusable as
  printed); pooled direct, bakevis (vertex normals), identity, footprint,
  gradient, radius and component results are unaffected.
- Exported sampling reads the 8-bit sRGB GLB PNG, not the linear float
  texture (quantisation included in exported numbers).

## Decisive next action (one)

Parent-owned W74 A/B (new freeze, same W72 retained-synthetic protocol):
align the production raster pixel centre with the bake integer centre in
`renderTextured`/`evaluateTexture` only (PixelCentres `(x+0.5)` -> bake
centre), re-run the single prospective held-out evaluation, and compare
held-out PSNR against the W73-predicted centre0 gains (+4.8 dB ordinary,
+3.7 dB thin-gap on interior exported). If the held-out gain is far below
prediction, H5 is downgraded and the thin-gap diffuse residual (subpixel/
roughness/footprint-level sampling) becomes the lead. Do not tune poses,
mesh, atlas size or gates before this single-variable test.

## Files and verification

| file | bytes | SHA-256 |
|---|---|---|
| `tools/w73_diag.py` | 62,875 | `743e6980fd0941a240124e92180961bc79bc5a11ddd5fc88b596d2c9a00823c3` |
| `tools/w73_make_synthetic.py` | 8,442 | `47595ca9494ddbe84fc54688ca25fe0383672ebd75cd3af11a1092a4865cab14` |
| `tools/w73_freeze.py` | 1,377 | `4792bdc6726710ea86449765ad591cf6565f2a7782a097b25fe8dc45b10612ba` |
| `tools/w73_evaluate.py` | 24,771 | `aa167d8edd9f5d2c7b43550bf75853d45e991f43f82a9bc00222b0bceccd1c72` |
| `tools/w73_test.py` | 2,601 | `c69bd31def7402c6a3eed706524f8a77966f7849174d366a6550687e3525df46` |
| `Docs/07_validation/w73_preregistration.md` | 12,463 | `9ff473e9a70ee3bcc64d803c6c40d01a21a3be8fcb3f65508fdd6b6a6be406f6` |
| `Docs/07_validation/w73_evaluation.md` | (this report) | — |

All LF (0 CR bytes). Results under `D:/ARCMesh/W73-diag-20261212/results/`
with LF `SHA256SUMS` (15 entries, 1,310 B, file SHA-256
`dd464830de1a5fd6087d56200517378991f563bd021e4fd321128b0c60bc36b1`;
`sha256sum -c` rc 0, 15/15 OK re-verified). Dev rehearsal evidence retained
under `synth-dev/` (harness defects fixed pre-freeze in `tools/w73_*` only:
quaternion inverse, barycentric sign, offset sampler, np.float64 repr in
COLMAP writer, patch geometry, per-view pose planting, random-control
criterion). Nothing was deleted; generated dev bundles remain on disk.

## Commands and timings

Every non-trivial shell command was wall-timed (certainly-short greps/
listings/hash checks < 0.5 s untimed individually). Slowest single shell
command: the prospective evaluator run, **107.904 s** (internal wall
107.575 s; slowest launch `retained:thin-gap` 32.841 s; total launch time
107.471 s). Total timed shell time across the session ≈ **205 s**: prospective
108 s; dev synthetic generations/evaluations ≈ 93 s (gen 3.0 s + 13.1 s;
exact/pose/mesh evaluations 4.9 s / 18.1 s / 17.9 s / 18.2 s / 17.5 s);
freeze 0.296 s (77 hashes, preregistration `76febfd...`); zero-launch
preflight 0.315 s PASS; parity/unit tests < 0.5 s each; post-run extraction/
verification < 1 s each.

```text
python tools/w73_test.py                                                     (~0.2-0.5 s, PASS)
python tools/w73_make_synthetic.py --out …/synth-dev/bundle4 --seed 999 --cells-per-unit 18 --size 512   (13.082 s)
python tools/w73_diag.py synthetic … (dev exact/pose/mesh)                   (17.5-18.2 s each)
python tools/w73_freeze.py --root D:/ARCMesh/W73-diag-20261212               (0.296 s, 77 files)
python tools/w73_evaluate.py … --preflight-only                              (0.315 s, PASS launches=0)
python tools/w73_evaluate.py …                                               (107.904 s, rc 0)
sha256sum -c SHA256SUMS  (in results)                                        (rc 0, 15 OK)
```
