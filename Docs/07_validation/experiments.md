# Research experiments and autonomous improvement loop

This engine should support experiments run by a developer or coding agent without allowing optimization of a flawed score. The aim is robust, reproducible progress rather than perpetual hyperparameter search.

## Fixed experiment rules

Freeze development scene split, budget, metrics, and baseline commit before running. Change one primary variable at a time; log exact config and artifacts. Run small pilot before expensive sweep. For substantial results repeat seeds and representative domains. Reject candidates with significant geometry regression or increased failures even if photo loss improves. Define thresholds before seeing results. Keep final test set locked. No automatic changes to benchmark masks, alignment, data membership or failure handling.

## Prioritized experiments

| ID | Hypothesis | Control | Primary measurements |
|---|---|---|---|
| E01 | XMX and packed layouts improve actual training ops | oneDNN/plain SYCL/CPU | correct gradients, throughput, memory |
| E02 | ESIMD fused warps lower memory traffic | plain SYCL warp + score | depth parity, p95 time, bandwidth |
| E03 | Native streamed plane sweep fits high-res better | full volume small ref | depth F-score, peak VRAM, runtime |
| E04 | PatchMatch multi-mode retains difficult geometry | single mode/classical sweep | completeness, thin structure, repeated texture |
| E05 | Learned descriptor improves SfM | SIFT reference | registration, pose accuracy, time |
| E06 | Compact learned stereo improves classical MVS | classical same poses | depth error/coverage, mesh F-score, GPU hours |
| E07 | Pseudo-label + RGB loss beats either alone | pseudo only / RGB only | held-out geometry, robustness, uncertainty |
| E08 | Uncertainty and cycle filtering reduce false surfaces | fixed thresholds | calibration, free-space, accuracy/completeness |
| E09 | Neural SDF improves geometry | TSDF only | mesh F-score, normal, edge/thickness, hours |
| E10 | Adaptive brick residual improves global hash SDF | global field same initialization | seam error, detail, memory, time |
| E11 | Numerical gradient schedule improves geometry | analytic/simple gradients | Eikonal, detail, cost |
| E12 | Ray compaction + recompute fits 16 GB | baseline saved activations | gradient parity, peak, throughput |
| E13 | Bounded pose refinement improves real geometry | fixed SfM | pose error, depth consistency, mesh metrics |
| E14 | Explicit mesh refinement recovers detail | extra SDF training equal time | edge/thin recall, topology, free-space |
| E15 | RT accelerated visibility worthwhile | SYCL BVH/CPU | hit parity, p95, rebuild cost, memory |
| E16 | Adaptive sampling/resolution improves quality per hour | uniform | fixed-time accuracy and coverage |
| E17 | Sparse local attention helps matching | compact CNN | registration, memory, training hours |
| E18 | Diffusion-inspired depth update helps ambiguous mode | recurrent update | multi-mode accuracy, failure rate, budget |
| E19 | Submap streaming preserves seams | monolithic feasible small scene | global alignment, seam error, scalability |
| E20 | Texture view labeling improves output | per-face best score | seam/blur, held-out color, unchanged geometry |

## Local experimental scheduler design

A native runner reads queued JSON experiment definitions, enforces one heavy GPU job at a time, resource caps and allowed data roots. It launches worker subprocess, monitors heartbeat and memory budget, stores stdout/stderr and structured metrics, checks completion, and queues further allowed candidates only after gates. No network compute. Save all failures, don't silently rerun until lucky seed. Budget on wall time/GPU hours; stop when cap exhausted. A local agent may propose code/config changes but cannot self-approve a new metric, edit held-out labels, or overwrite baseline artifacts. Require human review before accepting major architecture changes.

Candidate promotion: unit tests → tiny benchmark → fixed dev subset → full dev evaluation → review Pareto trade-offs → optionally release test once. Compare to immutable baseline and best prior; if result not statistically/operationally meaningful, keep simpler implementation. Track regression domain-by-domain. Search over architecture choices after reliable training, not before. Hyperparameter ranges must be tied to normalized loss units and actual hardware constraints. Use successive halving or small grid/random search, not enormous neural architecture search on one GPU.

## Experiment record template

```
experiment_id:
question:
baseline_commit:
candidate_commit:
config_hash:
data_split_hash:
environment_hash:
seed(s):
compute_cap_seconds:
peak_budget_bytes:
primary_metrics_and_acceptance:
secondary_metrics:
results_per_scene:
failures:
conclusion_and_next_action:
```

A claimed improvement needs measured artifact evidence. Empty result fields mean not yet tested, never 'estimated win'.
