# Storage and dataset streaming — project-specific environment

## Available resources (owner-provided)

- Approximately 5 TB Hetzner Storage Box, already mounted on the Windows 11 PC.
- Wired 1 Gbps Internet connection, with reportedly very good latency to the Storage Box.
- Relatively small local PC cache preferred; actual free SSD space, RAM, mount path/protocol and achieved network throughput must be discovered locally.
- All training, decoding, preprocessing and GPU computation remain on this PC and its Arc A770 16 GB. The Storage Box is storage, not a remote compute resource.

## Direction for the first implementation pass

Design the data subsystem from the start around a large remote-backed corpus and a configurable, bounded local working set. Prefer sequential transfers of scene-level or reasonably sized indexed shards over remote random reads of individual small files in the training hot path. Prefetch and stage the next scenes asynchronously while the A770 works on locally available batches. Keep metadata, sampler state, active checkpoints and frequently accessed intermediates local; archive verified copies and selected durable artifacts remotely as appropriate. Do not require the entire corpus or all extracted frames to fit on the PC. Support ordinary local paths as well as the existing mounted storage; avoid hardcoding drive letters, credentials or one network protocol.

Preserve original data/provenance, use checksums and resumable transfers, and ensure partially transferred files never become valid cache hits. Evict only reproducible or remotely verified cache entries; pin in-flight scenes and honor a configurable disk budget. Keep evaluation-only labels isolated from the trainer. Avoid unnecessary remote expansion of compressed video or duplicate full-resolution copies; preserve native resolution for quality-critical work. Keep sufficient free capacity on both tiers and account for temporary archives, extraction, snapshots/backup policy and intermediates. A disconnected mount must cause a clear, recoverable failure or pause, not data loss, silent empty datasets or accidental writes to a local fallback directory.

## First-pass measurements, not fixed implementation prescriptions

Check the existing mount and actual free capacity without modifying it. Measure representative large sequential reads, small-file reads, concurrent prefetch, decoding and local SSD throughput; compare against the rate at which the training/reconstruction pipeline consumes scenes. Measure cache hit rate, GPU data-wait fraction and remote bytes per useful sample. Use these results to choose shard layout, compression, prefetch depth, cache limit and eviction approach. A 1 Gbps connection has an ideal line-rate ceiling of 125 MB/s (roughly 119 MiB/s), not a guaranteed Storage Box transfer rate. Latency, protocol, server limits, contention and decode costs can dominate. Do not over-engineer a custom storage stack before benchmarking the mounted drive; redesign aggressively if measured I/O starvation warrants it.

Do not start bulk downloads in the groundwork pass. Establish a dataset registry, source adapters, license/split policy, path configuration and a small end-to-end remote-to-local ingestion test first. [Dataset catalog](public_dataset_catalog.md) gives acquisition priorities; several complete corpora exceed the available storage. Choose subsets and expand only after measuring training benefit and actual capacity.

Official references: [Hetzner Storage Box documentation](https://docs.hetzner.com/storage/storage-box/), [access methods](https://docs.hetzner.com/storage/storage-box/access/access-overview/), [Windows SMB mapping](https://docs.hetzner.com/storage/storage-box/access/access-smb-cifs/). These links do not establish which protocol is currently mounted or its real throughput. No access to the owner's machine or Storage Box was performed when writing this document.
