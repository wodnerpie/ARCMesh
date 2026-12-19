# Registration under bright studio / headlight (isolated candidate, not promoted)

Durable pointer record. Full hash-bound evidence lives in the workstream
evidence root on D: (captures/vaults are never stored in the repo).

## Workstream

- `D:/ARCMesh/reg-bright-20261217-v1/{RESULT,ADDENDUM}.md` — isolated
  candidate patch for the catastrophic registration blocker (both qualified
  photos-v6 and the closed v9 candidate registered only 2/60 on bright-studio
  and headlight confirmation captures; guided PnP added no views).
- Fresh synthetic dev scenes only (seeds 95xxx diagnosis, 960xx disjoint
  final-binary development comparisons below; 60 views, shuffled filenames, RGB-only
  inference; truth isolated in evaluator-held vaults on D:).
- No promotion or confirmation study is claimed. `photos-v6` remains the
  qualified default; guided frontier PnP remains default-off and unused here.

## Candidate (patch only, do not apply without re-confirmation)

`D:/ARCMesh/reg-bright-20261217-v1/candidate.patch`
(SHA-256 `a7773a76c7da4aa9a14c255af2fc7411d3729a10f865d2df7d9bfec1f94b3ff8`, src/ only):
retinex-style SIFT preconditioner (`src/sfm/extract_opencv.cpp`), island-bridge
frontier recovery for 1–2-view remnants (`src/sfm/island_bridge.cpp`),
strong-policy first attempt in `photos` and search-edge focal retry in
`align --auto-policy` (`src/app/photos.cpp`, `src/app/align.cpp`).
No quality gate, inlier floor, or search range was lowered.

## Outcome in brief

- Direct final-binary development runs (disjoint seeds 960xx, CPU): the
  candidate registered **60/60 views on all four scenes**, up from 2/60 on
  hl_var96 and 58/60 on hl_br96. **Only 2/4 passed camera accuracy**
  (hl_br96 and hl_mod96). Median centre error exceeded 0.05 on sb_clip96
  (0.05355) and hl_var96 (0.05583); hl_var96 also exceeded the focal ratio
  limit of 1.10 (1.10173).
- Both arms published only sb_clip96. Both passed its geometry checks
  (symmetric mean error 0.03627 base, 0.02445 candidate), but neither
  passed its camera checks. The candidate refused all three headlight
  meshes at surface quality. The base reached dense reconstruction only
  on hl_mod96 among those three, refusing the other two at alignment.
  **No scene passed both camera and geometry checks.**
- Tests: main `ctest -LE gpu` run 40/44 saved
  (`logs/ctest-cand-full.log`); the 4 failures were files missing from the
  acc17 base snapshot itself. A saved rerun of exactly those 4 passes 4/4
  (`logs/ctest-cand-rerun4.log`, fixtures copied test-side only). **No clean
  single 44/44 run exists** in this evidence; see ADDENDUM.md provenance.

## Key identities

- Base snapshot: `D:/ARCMesh/acc17/base` + corrected live
  `src/app/align.cpp` `5785e728…4305c`,
  `src/sfm/island_bridge.cpp` `7925ed64…5f677e7`,
  `src/sfm/incremental.h` `93b4a312…cd9d7`.
- Base exe `bac042d54ff68dfe4cc0e16187c63015d2e34260cf792bf47fb61fbe7098e7ac`;
  candidate exe `b83ec706314c33909e66bb618df48f5d5fe5c77164105c6e28b8f4e8aa4a28ae`.
- Final96 summary `evidence/final96-summary.json`
  `4367fb1ec2b15529511812af601c081d856e08f72008868193d6c37330a712ab`;
  hashes `evidence/hashes.txt`; test logs `9408fec6…fa83742` (40/44) and
  `57098f6d…434340` (rerun 4/4).
- Intermediate v1 candidate exe (extractor+bridge only) was overwritten in
  place during the session and is **not preserved**; its findings are
  superseded by the final-binary runs in ADDENDUM.md (see provenance table there).

Reproduce: build `candidate/` per `tools/build.py` in the evidence root, run
`arcmesh photos --images <scene> --output <fresh> --json`, then
`python tools/eval_glb.py <out> <vault>/vault.json` (evaluator only).
