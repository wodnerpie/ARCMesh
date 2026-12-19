# Local photogrammetry reference: Chocolate Dragon

**Active reference: CPU COLMAP 4.2.1 + OpenMVS 2.4.0.** The verified Dragon reference
is in `runs/rc-dragon-pilot-1548/colmap-openmvs-20261202/`. Metashape was considered
because it has a documented CPU path and possible Arc acceleration, but was not
qualified locally: the official MSI download failed certificate validation, and no
export-capable installation was available. Replacing the active engine would require
a fresh qualification, not a substitution into a locked benchmark.

## Outcome

Replace RealityScan as the active comparison reference and deliver an independently
replayable camera and dense-mesh baseline on the same RGB bytes as ARC Mesh.
DeepSeek OpenCode Go owns reference installation and operation; the supervisor
verifies artifacts and scores the comparison offline. Keep the
[original RealityScan pilot](realitycapture_object_pilot_spec.md) as historical evidence.

## Reference choice and qualification

- **Agisoft Metashape Professional 2.3.2** is the first choice: a widely used,
  end-to-end Windows photogrammetry package. Agisoft documents [full CPU-only
  processing](https://agisoft.freshdesk.com/support/solutions/articles/31000172512-hardware-recommendations)
  and [OpenCL acceleration](https://agisoft.freshdesk.com/support/solutions/articles/31000150614-general-information-related-to-gpu-processing).
  Verify the A770 on this host from a real processing log; device discovery is
  not enough. If Arc processing is unavailable, use CPU.
- Obtain the [official signed installer](https://www.agisoft.com/downloads/installer/)
  and an existing lawful export-capable license or the official 30-day trial.
  Demo mode cannot save or export. If licensing or installation blocks access,
  qualify the open-source fallback: pinned native CPU COLMAP for sparse alignment
  plus [OpenMVS](https://github.com/cdcseacave/openMVS/releases/tag/v2.4.0) for CPU
  densification, meshing, and texturing. Standalone COLMAP's standard dense
  stereo does not provide the required CPU path. Pin and test both fallback
  binaries before reporting it as the reference. Do not mix engines across rows
  of a frozen comparison or substitute a trial-only result for reproducibility.
- Use the supported CLI or vendor script interface first. The same DeepSeek
  operator handles the GUI only through Cua Driver, entirely in the background.
  Use the official RealityScan uninstall route separately; preserve the user's
  original `H:\Reality Capture pers` projects and all ARC Mesh evidence.

## Frozen pilot and outputs

1. Rehash `runs/rc-dragon-pilot-1548/images/` against `manifest-frozen.json`:
   32 original JPEGs, including `DSC_1498.jpg`, which ARC Mesh attempted and
   did not register. Do not pass reference depth, cameras, masks, scale bars
   or control points to either engine. Preserve both ARC Mesh meshes and the
   existing camera model, as described in `runs/rc-dragon-pilot-1548/REPORT.md`.
2. Before inspecting new results, record version, full settings and backend,
   including feature and depth-map resolution, filtering, mesh and texture
   resolution, and how components are handled. Start Metashape at a documented
   medium-depth preset. Verify any Arc attempt under both desktop probe lanes,
   with one owned compute worker, and stop on timeout, error or loss of coverage.
   Record any fallback and actual compute backend. Keep all inference local.
3. Use a fresh run directory. Preserve native registration and all component
   counts, an unsimplified triangle mesh, a textured export if supported, exact
   replay commands, phase/wall timings, hardware, and application logs. Export
   per-image camera names, poses and intrinsics in a frame documented consistently
   with the mesh. Verify a nonempty finite mesh and that the registered image
   identities belong to the photo manifest. Do not trust a process exit alone.
4. Compare the successfully completed outputs using the [reference protocol](../07_validation/metrics.md#object-release-comparison-against-the-local-reference)
   and one camera-derived orientation-preserving Sim(3), with no mesh fitting or
   retrospective cropping. Report attempted/registered counts, bidirectional
   area-weighted surface distances and topology. Report appearance only under
   a common texture protocol. Different detail presets or CPU/GPU backends must
   be disclosed; Dragon has no independent scan, so agreement is not accuracy.

The pilot informs benchmark qualification and does not establish parity or promote
any ARC Mesh default. Keep T034 paused. Preserve failed arms and original files.

## Next development check: independently scanned objects

Replay the chosen native CPU COLMAP + OpenMVS profile on the two frozen 12-image
sets, `runs/w1-own-dtu-scan1-all12` and `data/dtu-mvs-scan6-rect-w2dev/images`.
Keep the Dragon tool versions and profile; let the preset's resolution limits
apply to these smaller inputs and record the actual image/depth sizes. Keep both
sets as development data. The [W2 photos-only spec](w2_photos_only_geometry_spec.md)
identifies the matching ARC Mesh models, three reconstruction arms, scan files,
and scoring conventions. The external reference and ARC Mesh both independently
solve from photos only; the scanner and rig cameras are read only after reconstruction.

Return camera TXT in the mesh frame, unsimplified mesh, stage timings, hardware,
registration and image hashes for each object, regardless of pass or failure.
Compare each engine to the same scan using a single camera-derived orientation-
preserving Sim(3), with the established DTU proxy disclosed. Report accuracy p90,
recall and F at 5 mm, completeness median, censoring and topology. Do not select
settings post hoc, change product defaults, or claim held-out parity.
