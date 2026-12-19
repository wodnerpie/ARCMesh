# W3 specification: object surface and textured GLB export

## Outcome

Deliver a usable Blender export from ARC Mesh's native photos-only geometry.
Vibe owns diagnosis, implementation, replay, and one report of the result.
The [product contract](../00_overview/requirements.md#product-and-release-scope)
offers **Preserve gaps** and **Make watertight** per export, with inferred
geometry identified separately. Work through the native `arcmesh reconstruct`
export seam or an existing native export command; the desktop workbench uses
the same policy later.

## Starting evidence

- Read [existing texture and GLB conventions](../05_surface/texturing.md#export-contract)
  and [surface cleanup](../05_surface/mesh_extraction.md). Reuse the native
  atlas, bake, audit and Blender import checker. The analytic T022 sphere
  already imports closed, outward, and textured; preserve that regression.
- `runs/w1-own-recon-dense8-glb/` is the frozen real RGB-to-GLB demo.
  `supervisor-blender-import.json` records that Blender 5.2 imported UVs,
  a material and an embedded sRGB texture, but found **1,336 normal
  mismatch faces**, 2 degenerate faces and 27,520 welded boundary edges.
  Attribute source geometry, seam duplication, coordinate transforms and
  checker behavior separately before changing the exporter. Open surfaces
  are valid in Preserve gaps; signed volume is not an outwardness test for
  open geometry.
- Use `runs/w1-dense-calibration-soft/REPORT.md` for the quality-scored
  photos-only DTU meshes on `D:/ARCMesh-w2-w1pp-soft/`. Use at least one as a
  second real fixture while keeping its W1 and W2 settings frozen. Prefer
  reusing copies of geometry and checkpoints over remaking them. Use the
  [Dragon pilot](../../runs/rc-dragon-pilot-1548/REPORT.md) as a larger
  development control if bounded. The A770 workstream has proved an opt-in
  calibration gain on DTU, but W1 guard research is separate.

## Deliverables and gates

1. **Baseline and fix the export defect.** Freeze input hashes, commands and
   pass/fail metrics for the real case and analytic control. Separate true
   winding/normal defects from texture seams and import conventions. Verify in
   headless Blender: finite positions/normals, consistent orientation, valid
   indices/triangles, UV range, assigned base color material, and embedded
   sRGB texture. Report coverage and measured/unobserved texels separately
   from gutter color. Do not silently drop unsupported visible regions or
   alter the W2 raw mesh artifact. Use untextured evidence as well.
2. **Implement one export-policy slice.** Preserve gaps emits the measured
   surface with zero inferred faces. Make watertight may add bounded,
   explicitly labelled fill on suitable loops. It must keep observed vertices
   and faces geometrically intact, preserve provenance across atlas seams,
   and report inferred face count/area in machine-readable output. Expose
   inferred faces in Blender or via a verified interoperable mapping; do not
   confuse unobserved texture with inferred geometry. An unsupported mesh
   (e.g. ambiguous/non-manifold loops, geometry requiring unsupported large
   completion, or an audit failure) must return an actionable failure
   without publishing a successful watertight result. Do not claim closure
   from export success or edge count alone: verify manifold orientation,
   boundary and intersection handling on known fixtures.
3. **Verify real output and recovery.** Run the ordinary product entry point
   on the development fixtures and validate with existing native GLB checks
   and headless Blender import. Include a closed control, an open shape with
   known fill, an ambiguous refusal and resume/flag-switch behavior. Verify
   that both policies use the same observed source artifacts and that the
   default and existing artifacts remain usable. Report CPU wall time and
   resource limits, exact builds/test commands, artifact hashes, and any
   quality bar that remains unmet. If the real mesh cannot be safely filled,
   deliver verified Preserve gaps and the tested refusal, and quantify what
   prevents real watertight acceptance.

Put bulky outputs and build trees under `D:/ARCMesh-w3-object-export/` because
the repository volume is nearly full. Keep a small report and replay index
in the repository when possible. This checkpoint uses CPU and headless
validation; any later A770 run requires the existing one-worker dual-lane
monitor. Keep all existing files, defaults, W1/W2 production code and
the desktop sketch intact; coordinate any shared build-file edits. Native
Windows C++20 throughout the production path, no new runtime-heavy
dependencies, no user GUI needed, and T034 stays paused.

## Follow-up: verify that watertight means an embedded closed surface

The [first checkpoint](../../runs/w3-object-export/REPORT.md) improved the
frozen dense8 Preserve gaps import from 1,336 to 96 normal mismatches; the
supervisor reimported the published GLB and confirmed the raw mesh hash and
export-only replay. The real meshes have non-manifold edges and were
correctly refused. The current bounded fan and edge-count check do not prove
safe closure on a concave loop, an existing chord, overlapping components,
or a cap that intersects the observed surface. The two-primitive GLB unit
test does not demonstrate a successful watertight product export in Blender.

Vibe owns the remaining safety and serialization gate:

1. Reproduce at least one invalid closure which the existing fan accepts.
   Accept only a demonstrably safe, bounded subset of fills. Refuse ambiguous,
   degenerate, coplanar-overlapping or intersecting results; check both the
   starting mesh and additions as needed. Verify post-fill edge orientation,
   vertex manifoldness, and outwardness for closed components. An input
   already closed by edge count can still have invalid geometry and must
   not bypass the needed checks. Scope this to a conservative fill; no broad
   remeshing or unsupported real-scene completion.
2. Verify one known open mesh through the product export seam and headless
   Blender. Check welded closure despite UV/material splits, consistent
   normals, observed positions and faces, and selection of the exact
   inferred faces via `ARCMeshInferredFill`. Distinguish an open export that
   meets Preserve gaps from a closed export in the checker. A signed volume
   of an open mesh alone says nothing about either policy.
3. Keep the GLB and export metadata coherent on an exception or an incomplete
   write. Reuse existing publication/checkpoint mechanisms where possible.
   Verify preserve→successful watertight→preserve using the same observed
   input; also verify a refusal leaves the last successful artifact pair
   intact and cannot be mistaken for a successful watertight run. Re-run the
   existing GLB, mesh and pipeline tests and the two real refusal cases.

Use fresh paths under `D:/ARCMesh-w3-object-export/`, without overwriting prior
evidence. Record exact outputs, probe-free CPU verification and any remaining
real-mesh limits. Do not start a GPU worker or alter W1/W2 production code.

**Supervisor verification and remaining gate.** The positive analytic box
fixture imported in Blender with zero boundary edges, zero normal
mismatches, and 2,618 observed faces plus 60 in `ARCMeshInferredFill`.
This verifies the GLB and labeling seam. The current checks compare cap
triangles with observed and other cap triangles, then count final edges.
They do not certify observed-observed intersections, manifold vertex
links or outwardness per closed component. Already-closed inputs bypass the
cap checks entirely. The `--device gpu` replay in the report skipped GPU
stages in its recorded manifest; `ONEAPI_DEVICE_SELECTOR=level_zero`
alone does not prohibit A770 use if replay misses a checkpoint.

Close the remaining gate with a small, bounded validator or a demonstrably
safe narrower subset. First produce failing tests for already-closed
intersecting components and an edge-manifold but pinched closed vertex,
plus inward/degenerate closed controls. Keep the existing positive box
and preserve-gap path. Use a CPU-only fixture and verify the actual
accepted GLB in Blender without requiring GPU checkpoint reuse. If
validation is impractical for current real capture topology, document the
supported cases and fail without certifying unchecked geometry. Check
that a refusal does not replace the last successful GLB/metadata pair,
that interruptions cannot advertise a mismatched pair as success, and
that a change to the validation policy invalidates old export checkpoints.
Keep this follow-up bounded; retain an explicit verified Preserve gaps
path if the full watertight gate cannot be met.

## Full 12-view photos-only texture qualification

The [development replay](D:/ARCMesh-w3-photosonly-export/evidence/READINESS.md)
uses native DTU scan1/scan6 camera solutions and the previously scored
geometry. The supervisor verified all 55 checkpoint files in each copy
against the originals. Twenty-five fingerprints include the device, so
changing the flag to CPU would recompute geometry. Run with `--resume`
and the matching GPU configuration only when the A770 lease is free,
under both desktop probe lanes. Verify actual stage skips, unchanged
mesh SHA, texture provenance, and independent GLB import. An experiment
that unexpectedly redoes geometry cannot establish cache-only reuse.

The paced-build scan1 replay kept the source mesh SHA and skipped the
28 upstream stages. The atlas stage succeeded in 262 seconds, then
the bake stage refused after rebuilding a different atlas digest at
the same 1376×1376 dimensions. No texture or GLB was published. The
worker receipt is under
`D:/ARCMesh-w3-photosonly-export/replay1/probes/desktop-probe-20261202T155030Z-cbcb6c64/`;
the final monitor summary is missing, so do not qualify responsiveness
from the raw CSV alone. Reproduce the atlas record round trip first:
test whether serializing the derived density at 12 significant digits
changes the layout, then check request reconstruction and chart order
if it does not. Keep the digest refusal intact.

The revision-2 positive CPU box export and its hash-mismatch recovery were
verified. Before certifying arbitrary valid-looking shells, close two
specific holes in that revision: the observed pair audit currently skips
all pairs sharing a vertex, which also skips overlaps beyond the shared
feature; `verifyExportPair` returns on malformed or incomplete JSON even
when the previous manifest says export succeeded. Reject the former and
invalidate the latter without deleting the user's last export during
preflight. A normal refusal and a failed preflight must preserve usable
prior output. Keep this final check scoped to the existing export path.

**Photos-only Preserve-gaps qualification (scan1, verified).** The supervisor-monitored
replay of the paced 29-stage scan1 checkpoint (probe desktop-probe-20261202T200801Z-98c2ad1e,
953.5 s, both lanes 9569 samples / 0 timeouts / 0 errors) with revision-3 export and
`--export-policy preserve` skipped all 29 geometry stages byte-identical (mesh.ply
sha256 a7c42efc...) and produced model.glb sha256 70ed5520... (126,990 triangles, 0 inferred
faces, export_revision 3, glb_sha256 == file hash). The atlas record v2 (max_digits10)
round-tripped on the real mesh: recorded and rebuilt layout digest both 45dcc940df112d7c.
Headless Blender `--expect open` passed with zero failed checks; welding the GLB by position
reproduces audit exactly (69,255 vertices, 10,176 boundary edges, 8 non-manifold) — gaps are
preserved. The raw GLB contains four duplicate index triples. Counting each
once reproduces both Blender's triangle count (126,986) and the position-welded
boundary count (10,180); no gate changed.
Evidence: D:/ARCMesh-w3-photosonly-export/replay2/validation/VALIDATION-REPORT.md.

**Appearance consumption (dev-only).** The qualified scan1 Preserve-gaps GLB/AMTX
(70ed5520.../dbe05140...) was consumed by the W5 v5 common renderer at 400x300 on targets
2/6/10/14 with per-arm producer Sim(3)s (align-scan1-pacing scale 336.33352007895144;
sparse-txt-1 scale 87.64668167828407), native support = AMTX valid texel of the winning
face. Development numbers only — no gate, no release claim. Evidence:
D:/ARCMesh-w5-appearance-dev/release-scan1/ (REPORT.md, appearance-release-scan1.json).
