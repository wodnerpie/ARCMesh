# Development Advancement — long-term project tracker

This folder is the parent-maintained record of where ARC Mesh stands, built for
the long picture rather than the current task. The parent creates, updates, or
removes `.md` files and subfolders here whenever the project state materially
changes. Subagents may read these files but must never modify them.

## How to use this folder

- `STATUS.md` (this file) — the living snapshot: product state, open blockers,
  active work. Keep it current; rewrite sections as facts change.
- Topic subfolders/files may be added for durable threads (e.g. qualification
  history, scaling limits, host/measurement constraints) when a topic outgrows
  a paragraph here. Prefer updating this file over scattering notes.
- Evidence stays in its proper homes (audit reports, lease packages, git).
  This folder summarizes and points; it does not replace primary evidence.

## Current snapshot — 2026-12-19

Product: unordered RGB photos → alignment → dense reconstruction → textured
GLB for Blender. Qualified CPU defaults (`photos-v6`,
`publication_policy=surface-quality-v1`) unchanged throughout.

### What is established

- **bf4**: fully qualified generation. Same-binary CPU→GPU speedup replicated
  at median ~1.57× across two cases (comparator-side criteria; GPU remains
  experimental/unqualified).
- **bf5 (current code)**: parallel CPU depth/refine groups integrated
  (−15–16% CPU end-to-end, byte-identical artifacts, group-wall
  instrumentation). Expanded case is official fair pair #1 (1.3245×,
  comparator v12.5). **BF5 support claim not established** — needs a second
  fair pair (T6); both T6 attempts died on host responsiveness spikes.
- Comparator lineage v12.5 governs (bf4 + bf5 audited pairs). Build preset
  repaired: default workflow lands on the verified optimized directory;
  quarantined blank-flags cache untouched and guard-protected.

### Open blockers (see audit-area disposition register for exact reopen criteria)

1. **Host responsiveness kills long runs.** Single >200 ms graphics samples
   (or whole-machine stalls) fail ext5 mid-arm despite clean prechecks.
   Forensics: two distinct mechanisms; no idle witness can certify survival.
   T6 NO-GO on this host/sampler until a funded protocol exists
   (attribution-grade instrumentation is now live-proven, but attributes
   only — it cannot certify survival).
2. **Alignment dominates and scales superlinearly.** ~67% of CPU wall,
   ~86% of GPU-arm wall; 12 focal candidates retained until ranking
   (est. 110–170 MB at 64 views, inference-labelled). Wall 215 s → 1093 s
   from 40→64 views.
3. **Larger captures exceed memory/wall gates.** Qualified scope
   ≤47 views × ≤228 px. 64×228 step failed (PeakJob 2.25× baseline,
   wall ~2× model). ~130 MB of peak is unattributed (align state +
   allocator retention), instrumentation drafted but not yet leased-run.
4. **GPU optimisation frozen.** Dense-only upside capped ~1.15× e2e by the
   CPU align floor; paced-yield is responsiveness-gated. Reopen needs the
   bf5 verdict chain plus an envelope disposition with fresh lane evidence.
5. **Segmented resume: infrastructure governing, credit not yet earned.**
   S1+S2 executed (after a test-hang diagnosis/fix), audited, and the v12.6
   governing marker is issued (`10f92af7…`): comparator v12.6 now governs
   segmented-resume evidence (diagnostic `RESUME_COMPATIBLE` only, never
   speedup credit). BF5 resume credit still requires its own executed lease
   under the pilot consumption package (≤180 s per invocation governs).
6. **Multi-core (cap-8) contingency unmeasured.** Zero-effect on the
   governed 4-core lease by construction; needs a ≥8-core verification
   window (memory gate first) before any integration.

### Recently landed (context, not blockers)

- Group-wall comparator semantics (v12.4) + audited lineage pairs (v12.5).
- Memory probe v2.1: compiles, overhead ~0% on baseline A/B; 48 B/pixel
  accounting corrections applied.
- Responsiveness probe tranche: stage-1 debts discharged, live stage-B
  executed + audited ACCEPT, and passive instrumentation integrated into
  the shared tree (committed `aa71822`; successor binary identity, sampler
  self-pin segregated; yield decomposition closes — mean actual sleep
  12.24 ms vs 1.5 ms nominal). Any pacer/yield change itself remains
  NO-GO pending a funded K-pair protocol and re-baseline controls.
- Ext5 responsiveness envelope ratified and governing; historical G3
  verdicts segregated, never pooled.

### Active work at snapshot time

- Comparator v12.7 executed proofs (verifier): design audited ACCEPT;
  successors-pair lineage execution on the clear window after the align
  lease. Segmented-resume lease itself stopped pre-launch at the v12.6
  lineage gate (no attempt consumed).
- Terminal audit of the leased align-attribution cell (audit owner).
- Sampler re-baseline completion queued for the next clear window (monitor;
  witness met, CPU/GPU/photos minima deferred under contention HOLDs).
- Align lease landed: candidate-retention hypothesis refuted (≤10 MB);
  ≥115 MB committed remainder still unattributed (sampler never wired);
  CandidateModel calibration gate not met (27.6% > 25%, refit owed).
- Parent-owned decisions still open: K-pair yield funding, any future T6
  attempt protocol. Everything else accepted-and-waiting, or NO-GO above.

## Update discipline

Rewrite the snapshot sections when a blocker opens/closes, a claim changes
status, or active work changes materially. Date each snapshot. Keep entries
short and factual; link evidence by path/hash instead of copying it.
