# RESULT — photos-only CPU end-to-end (fresh confirmation)

## Verdict

**No arm passes the frozen usable gate on any confirmation scene.** The
shipped-default path (A0) fails at registration on all four scenes.
A candidate policy composed of existing shipped flags
(`align --verifier opencv --pnp-local --rank-common`, A1) registers the
two ring captures (C1 sphere, C4 box) at 24/24 with sub-degree median
rotation error, but not the fibonacci wide-baseline ellipsoid/bumpy scenes
(C2: 10/24, C3: 6/24). Where registration succeeds, the new
shading-invariant chromaticity exact-consensus arm (A2,
`--exact-consensus --exact-chroma --exact-scale 0.5`) is dramatically more
precise than the sweep default (precision@0.1 0.994 / 0.848 vs 0.853 /
0.705; symmetric mean 0.055 / 0.048 vs 0.069 / 0.071) yet still fails
completeness clauses: p95 (unseen polar caps on ring captures), component
count (49–92 shards), open-shell signed volume, and texture MAE.

This workstream's deliverable is that measured boundary plus one landed,
default-off production improvement (chromaticity agreement) with native
regression proof. It does **not** qualify the prior exact-consensus mode:
that evidence supplied synthetic cameras and truth depth bounds, and its
reported native-test precision (0.992) does not reproduce — remeasured on
the current code before any change: **precision 0.941289, coverage
0.9887, overall 0.930652** (`exact_consensus_tests`, baseline log in
evidence). Prior artifacts are preserved untouched.

## Provenance (photos-only audit)

- Inference input per capture: a directory of 24 PNGs with random hex
  filenames (seeded shuffle; no order cue, no EXIF). The runner refuses
  non-image files and hashes every input before running
  (`provenance.json` per invocation, with full argv, exe sha256
  `f269e083…`, rc and timings).
- No `--depth-min/--depth-max`, `--views`, masks or truth-derived values
  appear in any confirmation argv. Depth ranges come from each arm's own
  estimated sparse model (manifest: "range […] from sparse-quantiles").
- Evaluation reads only the vault (`truth.json` + surface samples) and the
  finished run outputs; its similarity alignment (trimmed ICP over surface
  samples; camera-centre Umeyama for camera scoring) is never fed back.
- Confirmation captures were generated from hashed specs after PLAN.md was
  frozen, and hashed in `freeze-manifest.sha256` (104 files) before any
  arm ran. One attempt per arm/capture; failures recorded, not retried.
  A1/A2 share the deterministic align prefix (same policy invocation
  output, hash-recorded in provenance); A2 is a separate reconstruct
  attempt on that model.
- Discarded diagnostic: dev `oracle/` runs used a buggy diagnostic
  quaternion conversion and are excluded from all conclusions.

## Confirmation results (frozen gate, truth units)

Gate: sym-mean ≤0.05, sym-p95 ≤0.10, largest ≥0.90, components ≤20,
|vol| ≤0.07, texture MAE ≤0.20, textured recall ≥0.40.

| scene | arm | registered | symMean | symP95 | prec@.1 | rec@.1 | comp | largest | vol | MAE | texRec | usable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 sphere ring24×2 | A0 default | 2/24 rc1 | – | – | – | – | – | – | – | – | – | False |
| | A1 policy+sweep | 24/24 | 0.0687 | 0.2925 | 0.853 | 0.810 | 159 | 0.848 | −0.852 | 0.334 | 0.276 | False |
| | A2 policy+chroma-exact | 24/24 | 0.0552 | 0.3675 | **0.994** | 0.771 | 49 | 0.976 | −0.979 | 0.211 | 0.347 | False |
| C2 ellipsoid fib24 | A0 | 0/24 rc1 | – | – | – | – | – | – | – | – | – | False |
| | A1/A2 | 10/24 rc1 | – | – | – | – | – | – | – | – | – | False |
| C3 bumpy fib24 | A0 | 2/24 rc1 | – | – | – | – | – | – | – | – | – | False |
| | A1/A2 | 6/24 rc1 | – | – | – | – | – | – | – | – | – | False |
| C4 box ring24 | A0 | 5/24 rc1 | – | – | – | – | – | – | – | – | – | False |
| | A1 policy+sweep | 24/24 | 0.0706 | 0.1862 | 0.705 | 0.848 | 148 | 0.870 | −0.403 | 0.378 | 0.143 | False |
| | A2 policy+chroma-exact | 24/24 | **0.0484** | 0.1909 | 0.848 | 0.877 | 92 | 0.949 | −0.508 | 0.269 | **0.450** | False |

Camera accuracy where A1 registered: C1 rotation median 1.62°, centre
0.0136 rel., focal ratio 1.142; C4 rotation 0.58°, centre 0.0069, focal
0.956. A2 precision/recall show the reconstructed surface that exists is
accurate; failures are completeness (caps the ring never saw, open-shell
volume) and shard components, not surface placement.

## What the dev phase established (mechanisms, not just outcomes)

- **Verifier**: shipped-default native verifier verifies ~0–18 pairs on
  these captures and registration stalls at 2–6 views. `--verifier opencv`
  verifies 21–101 pairs and registers fully on ring captures. This is the
  single largest align gap.
- **Registration growth**: fibonacci (~50° nearest-neighbour) scenes stall
  in PnP growth ("2D–3D support 0 < 12") at coarse-ish texture scales;
  `--pnp-local` (LO-RANSAC resection) rescued dev fib24 scenes with finer
  texture (D6: 24/24) but not C2/C3 here. Texture feature scale is a
  first-order variable for both SIFT matching and texel-exact dense votes.
- **Focal ambiguity**: centred-object rings admit a focal↔distance
  tradeoff; winners vary (dev focal ratios 0.73–2.00 across policies).
  `--rank-common` was best on most dev scenes (0.91–1.05) and is the A1
  policy; `--focal-profile` improves some (D11: 0.82) and refuses others.
  No shipped policy is reliable here — this bounds dense accuracy today.
- **Dense estimator**: on lit colour texture, luminance-exact argmax
  depth accuracy ≤0.1 was 0.237 vs chromaticity 0.647 (oracle probe, dev
  only). End-to-end A2 confirms the direction (precision@0.1 ≈0.99/0.85).
- **Cost**: luminance exact at 384px×24 views took 637 s for the stage
  and produced a 4.8M-triangle mesh whose atlas stage exceeded 108 min
  (dev run terminated by operator; manifest preserved with atlas
  pending). Chromaticity at scale 0.5 on 320px confirmation scenes ran
  the full textured pipeline in 72–111 s per scene. Working scale is a
  usability-critical parameter, not a detail.

## Production change landed (default-off, gates preserved)

`src/geometry/exact_consensus.{h,cpp}`: new `ExactAgreementMode`
(Luminance default / Chromaticity), chromaticity abstention floors
(channel-sum and saturation), vote = max per-channel normalised-RGB
difference ≤ tolerance.
`src/app/reconstruct.cpp`: `--exact-chroma [--exact-chroma-tolerance X]`
(opt-in; requires `--exact-consensus`, CPU-only via the existing exact
refusal; fingerprint tokens appended only when enabled).
`tests/geometry/exact_consensus_tests.cpp`: new lit-sphere test with
per-view exposure scalars — luminance precision 0.161 vs chromaticity
0.963 (coverage 0.926, bgValid 0). Default luminance metrics unchanged
(0.941289 / 0.9887 before and after).

Regression evidence on the fresh binary (`f269e083…`):
- `ctest -LE gpu`: **35/35 pass** (incl. new chromaticity test).
- App-binary acceptance: **0 failures** (1 reported-class informational).
- Input-resume integrity: **0 failures**.
- Refusals: `--exact-chroma` without `--exact-consensus` rc=1 (named);
  `--exact-consensus --device gpu` rc=1 (named).

Not promoted: flipping any default. The A1 align policy and A2 dense
flags remain explicit opt-ins; a future `photos` command bundling them
is the natural product step, gated on fixing registration growth and
focal selection first.

## Limitations and what would unlock them

1. **Default align path**: native verifier + PnP growth fail on most
   centred-object captures tried here. Unlock: promote a measured
   verifier/PnP policy (needs its own frozen qualification; defaults in
   this workstream preserved), or finish global-init registration growth.
2. **Focal selection**: ±5–20% errors on rings distort dense geometry
   non-similarly. Unlock: dense-photometric focal scoring (candidate
   models scored by multi-view agreement, not just sparse tracks), or
   joint camera+depth refinement.
3. **Completeness**: ring elevations never see polar caps; signed volume
   of the open shell fails by construction, and exact completion leaves
   shard components. Unlock candidates (untested on confirmation by
   design): `--export-policy watertight` for volume, seeded/component
   extraction for shards — both need fresh dev scenes to qualify.
4. **Texture**: MAE 0.21–0.38 even where geometry is precise — bake view
   selection under ~1–2° camera error and 5–14% focal error misplaces
   texels at this texture scale. Unlock follows (2).
5. **Scope**: synthetic, black-background, PNG, centred single object,
   24 views. Real backgrounds (informative to dense votes), JPEG,
   off-centre framing and fewer views are unmeasured here; dev probes
   showed gradient backgrounds voting into existence in both estimators.
6. **Cost ceiling**: exact stage is O(views²·planes·pixels) with a second
   agreement-volume recomputation in completion; scale-1.0 at 384px is
   minutes-to-hours end-to-end. Counts caching (noted in the prior
   RESULT) is the obvious optimisation.

## Reproduction

Evidence root: `D:/ARCMesh/photos-only-endtoend-20261213-v1/`
(builds, tools, logs, dev runs, confirmation frozen captures + manifest,
per-arm provenance/evaluations, LF `SHA256SUMS`).

```bat
call "C:\Program Files (x86)\Intel\oneAPI\2026.1\oneapi-vars.bat"
cmake --build D:\ARCMesh\photos-only-endtoend-20261213-v1\build\after
ctest --test-dir D:\ARCMesh\photos-only-endtoend-20261213-v1\build\after -LE gpu --output-on-failure
python D:\ARCMesh\photos-only-endtoend-20261213-v1\tools\run_photos.py --exe D:\ARCMesh\photos-only-endtoend-20261213-v1\build\after\arcmesh.exe --images D:\ARCMesh\photos-only-endtoend-20261213-v1\generation\confirm\c1-sphere-ring24x2\capture\images --out D:\ARCMesh\photos-only-endtoend-20261213-v1\confirm\runs\c1-A1 --arms default --align-extra="--verifier opencv --pnp-local --rank-common"
python D:\ARCMesh\photos-only-endtoend-20261213-v1\tools\eval_only.py --truth D:\ARCMesh\photos-only-endtoend-20261213-v1\generation\confirm\c1-sphere-ring24x2\vault\truth.json --run D:\ARCMesh\photos-only-endtoend-20261213-v1\confirm\runs\c1-A1\default\run --model D:\ARCMesh\photos-only-endtoend-20261213-v1\confirm\runs\c1-A1\model --out D:\ARCMesh\photos-only-endtoend-20261213-v1\confirm\runs\c1-A1\default\eval.json --gate D:\ARCMesh\photos-only-endtoend-20261213-v1\docs\gate.json
```
