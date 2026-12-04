> **SUPERSEDED 2026-12-04:** Active product roadmap (Phase 0–3) closed on 2026-12-04; active `.nra` format support has ended. Current canon: [`NRA_ROADMAP_2026-12-04.md`](NRA_ROADMAP_2026-12-04.md) (Stage 1: R&D Closeout & GitHub Repositioning → Stage 2: ITMO Academic Research Track). Kept below as historical record.

# NRA Roadmap — 2026-09-21

> **Статус трекера 2026-10-05:** handoff-трекер [`NRA_HANDOFF_NEXT_2026-09-24.md`](NRA_HANDOFF_NEXT_2026-09-24.md) закрыт (CLOSED as tracker) doc-sync сессией 2026-10-05; engineering-пункты этого roadmap не менялись — slice B / Phase 0 revoke+purge / Phase 1 physical sync остаются открытыми, как отмечено ниже.
> **Release-gate 2026-10-05:** пайплайн тестов L1/L2/L3 добавлен как гейт публикации — не начат ([`NRA_HANDOFF_NEXT_2026-10-05.md`](NRA_HANDOFF_NEXT_2026-10-05.md)); тесты не запускать, пока владелец не освободит ноутбук.
> **Канон 2026-10-06:** канон перенесён в [`NRA_HANDOFF_NEXT_2026-10-06.md`](NRA_HANDOFF_NEXT_2026-10-06.md); HF-токен импортирован в Keychain (запись 120 символов, валидность не проверялась, отзыв/перевыпуск owner-only); первый шаг — **протокол L1 и стоп**, прогон только после явного «ноутбук свободен» и отдельного owner-«да».

## Canonical state

- Repository: `/Users/stanislav/Проекты/NRA/nra`
- Local HEAD: `63cb53a`; source SemVer **2.7.0 unpublished** (version strings bumped locally, no tag created).
- Tag `v2.6.0` is frozen on `63cb53a` (2026-06-18) and was NOT moved.
- PyPI latest published version: 1.0.2; GitHub `origin/main` lags behind the local tree.
- Header: `FORMAT_VERSION` = 3, `HEADER_SIZE` = 32 (independent axes, unchanged).
- Product scope: Rust/PyO3 archive format for heterogeneous ML datasets with CDC deduplication, solid compression, local random access and optional HTTP Range streaming.

## North Star

Prove that a trustworthy random-access archive can reduce cloud transfer cost for heterogeneous ML datasets without reducing end-to-end training throughput or data integrity.

## Explicit non-goals until the gates pass

Do not add GUI, Registry, MCP/RAG, ANN/vector search, semantic read-time recovery, GPU/GDS/nvcomp, FUSE or new experimental codecs.

## Phase 0 — Security and correctness (local code DONE)

Target: 1–2 weeks.

- [ ] Revoke and rotate the committed Hugging Face token; purge it from git history. *(hygiene step, gated — NOT done; literals removed from scratch into env only)*
- [x] Replace process-local AES-GCM nonce generation with a unique archive/block design and AAD. (CSPRNG 96-bit nonce + `b"NRA1" || uuid || block_offset`; [`NRA_ADR_PHASE0_2026-09-21.md`](nra/docs/NRA_ADR_PHASE0_2026-09-21.md))
- [x] Bound manifest, compressed-block and recovery allocations.
- [x] Make malformed Flat/Varint manifests return errors, never panic.
- [x] Remove silent zero/neighbor fallback from ordinary `read_file`.
- [x] Add encrypted `StreamBetaWriter` roundtrip coverage.
- [x] Block or correctly implement encrypted delta append.
- [x] Sanitize registry tar paths and enforce per-entry/total limits.
- [x] Protect or disable writable SHM in multi-user environments. (default off, opt-in `NRA_SHM_CACHE`, `0o600`)
- [x] Add malformed-input fixtures. Fuzz targets: fixtures exist; full fuzz harness remains optional, still open.
  - [ ] Optional: full fuzz harness run in CI.

Exit gate: Rust/Python/security tests, fmt and clippy pass; mutated archives fail verification; no bounded-fuzz parser panic/OOM.

## Phase 1 — Canonical unpublished 2.7.0

Target: 2–4 weeks.

- [x] Decide whether local 2.7.0 is the canonical source. ([`NRA_ADR_PHASE1_2026-09-21.md`](nra/docs/NRA_ADR_PHASE1_2026-09-21.md))
- [ ] Synchronize GitHub, Cargo, Python, README, CHANGELOG and PyPI **physically**. *(gated; version strings and docs updated locally, push/tag/PyPI not done)*
- [x] Separate product SemVer, header format version and manifest version.
- [x] Keep one canonical HTTP reader. ([`HttpReader`](nra/nra-registry/src/http_reader.rs:6) deprecated; canon = `HttpRandomAccess` + `AsyncBetaReader` + `CloudArchive`)
- [x] Fix Python extras/dependencies and supported Rust/Python/OS matrix.
- [x] Make fmt, clippy and pytest mandatory CI gates. ([`ci.yml`](nra/.github/workflows/ci.yml); publish/release/HF workflows require green CI + `vars.NRA_PUBLISH`, which is NOT set)
- [x] Remove absolute `file://` links from the canonical doc set. *(stale v6 marketing claims remain only in historical combined docs, not in canon)*

Exit gate: clean checkout installs from documented commands, and release workflow cannot publish with failing checks.

## Phase 2 — Reproducible benchmark

Target: 4–8 weeks.

Compare NRA with WebDataset/WIDS, Mosaic MDS, LitData, FFCV and Lance on identical data and encryption modes. Record TTFB, cold/warm p95 latency, bytes/sample, end-to-end steps/s, encryption overhead, RSS/CPU/GPU and egress cost.

- [x] Slice A `local-fixture-v1` — local harness DONE ([`NRA_ADR_PHASE2_2026-09-24.md`](nra/docs/NRA_ADR_PHASE2_2026-09-24.md), [`bench/harvest`](nra/bench/harvest/__main__.py)). Run `bench/harvest/artifacts/20260924T121155Z-63cb53a65795/` (7 files): NRA plain+aes × sequential+pinned_access × cold+warm all `ok`; competitors skipped; `win_claimed: false`; `comparable: false` (dirty tree). FPS is not a KPI; run numbers are not product claims.
- [ ] Slice B — named dataset, HTTP Range reads, egress bytes → USD (user-supplied price; megfile only behind ImportError → skip; price not hardcoded; no auto-downloads). Not started.
- [ ] Exit gate — NOT closed by slice A: NRA must win one clearly defined workload on total cost or random-access latency without losing end-to-end throughput or integrity.

## Phase 3 — Pilot

Target: 8–12 weeks.

Select one real PyTorch/vLLM workload, measure GPU idle time, steps/s, egress and restart behavior, then add only pilot-required features.

If no pilot demonstrates measurable economic or random-access advantage, freeze NRA as a research prototype and use an established backend.

## Future research

Only after Phase 2: two-level block-group/chunk layout, raw/store mode for already-compressed media, trace-driven cache policy, offline semantic dedup with quality/fairness evaluation and a v2.6 migration matrix.
