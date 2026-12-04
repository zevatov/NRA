> **SUPERSEDED 2026-12-04:** Candidate v3 product layout is **cancelled** (active format support ended 2026-12-04). Only the analytical benchmark model (`T = T_manifest + N_requests * RTT + bytes_fetched / bandwidth + decode`) is carried forward as theoretical framing for Stage 2 (ITMO academic track) in [`NRA_ROADMAP_2026-12-04.md`](NRA_ROADMAP_2026-12-04.md). Kept below as historical record.

# NRA Future Handoff — 2026-09-21

Start only after Phase 0/1 local green AND GitHub/PyPI sync AND one real workload.

## Product hypothesis

NRA should compete on heterogeneous files, random HTTP Range access, deduplication, integrity, optional encryption and predictable egress cost. It should not compete on generic tabular analytics or raw sequential throughput.

## Benchmark model

`T = T_manifest + N_requests * RTT + bytes_fetched / bandwidth + decode`

Record bytes/sample, block amplification, cache reuse distance, p50/p95/p99 latency, steps/s, CPU/RSS/GPU, egress price and restart/resume time against WebDataset/WIDS, Mosaic MDS, LitData, FFCV and Lance.

## Candidate v3 layout

Do not implement before evidence:

- Block Group: 16–64 MiB sequential-compression unit.
- Chunk: 64–512 KiB random-access unit.
- Authenticated, bounded, versioned manifest.
- Unique archive/block nonces with AAD.
- Explicit RAM/disk cache policy validated by traces.

Success requires lower bytes/sample, no sequential-training regression, bounded cold-start, no synthetic data substitution and migration from v2.6.x.

Semantic dedup is offline preprocessing, never implicit read recovery. Zero-copy FPS is a diagnostic, not a product KPI.

If a pilot shows no measurable total-cost or random-access advantage, freeze v3 and document why an existing backend is preferable.
