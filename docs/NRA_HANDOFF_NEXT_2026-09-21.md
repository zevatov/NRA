# NRA Next Development Handoff — 2026-09-21 (SUPERSEDED)

> **SUPERSEDED:** this handoff is outdated. The current handoff is
> [`NRA_HANDOFF_NEXT_2026-09-24.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-24.md) — read that file for done / remaining / gated state, Phase 2 slice A results and required checks. The text below is preserved verbatim for history; do not act on it.

---

# NRA Next Development Handoff — 2026-09-21 (source 2.7.0)

## Repository and release state

- Product: **Neural Ready Archive** (NRA). Worktree: `/Users/stanislav/Проекты/NRA/nra`, branch `main`, HEAD `63cb53a`.
- Source SemVer: **2.7.0, unpublished** — version strings bumped locally ([`workspace.package.version`](nra/Cargo.toml:14), [`nra_datasets.__version__`](nra/nra-python/nra_datasets/__init__.py:14), [`CHANGELOG.md`](nra/CHANGELOG.md) `## [2.7.0] - 2026-09-21` marked "source only, tag not created").
- Tag `v2.6.0` is **frozen** on `63cb53a` (2026-06-18); it was NOT moved and no `v2.7.0` tag exists.
- PyPI latest published version: **1.0.2**. GitHub `origin/main` lags behind the local tree.
- Header axes unchanged: [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2) = 3, [`HEADER_SIZE`](nra/nra-core/src/format.rs:3) = 32.
- **Do not push.** All release actions are gated (see below).

## What is done (local)

Phase 0 — security/correctness, DONE in code. Contract: [`NRA_ADR_PHASE0_2026-09-21.md`](nra/docs/NRA_ADR_PHASE0_2026-09-21.md).

- CSPRNG 96-bit nonce per block + AAD (`b"NRA1" || uuid || block_offset`); legacy `crypto_version = 0` reads keep empty AAD; no dual-try auth oracle.
- Ordinary [`read_file`](nra/nra-core/src/beta_reader.rs:517) is strict: corruption / missing block → `Err`; holographic/zero fallback is opt-in only.
- Encrypted delta append is **BLOCKed** with an explicit `InvalidInput` error before any write; re-pack via [`BetaWriter`](nra/nra-core/src/beta_writer.rs) is the supported path.
- Bounded allocations for manifest / compressed blocks / recovery (limit tables in the ADR).
- SHM cache: default off, opt-in via `NRA_SHM_CACHE`, created `0o600`, foreign or world-writable segments refused.
- Registry tar upload: path sanitization, type filter, per-entry/total caps.
- Python wheel: dependencies and extras fixed, lazy imports, tests run against a built wheel.
- CI fmt/clippy/test gates mandatory in [`ci.yml`](nra/.github/workflows/ci.yml).
- Token LITERALs removed from scratch scripts into env. **Token revoke + git-history purge NOT done** (hygiene step, gated).

Phase 1 — local hygiene, DONE. Contract: [`NRA_ADR_PHASE1_2026-09-21.md`](nra/docs/NRA_ADR_PHASE1_2026-09-21.md).

- Version bump to source 2.7.0 without moving the tag; three version axes (product SemVer / header / manifest magic) documented in [`README.md`](nra/README.md).
- Legacy [`HttpReader`](nra/nra-registry/src/http_reader.rs:6) deprecated; canonical cloud path = `HttpRandomAccess` + `AsyncBetaReader` + `CloudArchive`.
- `file://` absolute links removed from the canonical doc set.
- [`publish.yml`](nra/.github/workflows/publish.yml), [`release.yml`](nra/.github/workflows/release.yml), [`sync_hf.yml`](nra/.github/workflows/sync_hf.yml) require green CI via `workflow_call` **and** `vars.NRA_PUBLISH == 'true'`. The variable is NOT set → real upload cannot happen.
- Phase 1 NOT done: physical synchronization of GitHub / PyPI / tag.

## Remaining / next order

0. **Token revoke + git-history purge** — hygiene step. Gated.
1. Choose ONE:
   - **Publish 2.7.0** — push, tag `v2.7.0`, PyPI, GitHub Release, HF sync. Fully gated; or
   - **Phase 2 benchmark harness** — reproducible comparison, can be built and run locally without any push.
2. Do **not** start v3: block-group layout, GPU/GDS, FUSE, MCP, GUI, Poincaré-as-product — non-goals.

## Gated steps (require an explicit user "yes")

`git push` · tag `v2.7.0` · setting/using `vars.NRA_PUBLISH` · PyPI upload · GitHub Release · HF sync · token revoke / git-history purge · Obsidian vault write.

## Phase 2 DoD (reproducible benchmark)

- Identical data and identical encryption modes across: NRA, WebDataset/WIDS, Mosaic MDS, LitData, FFCV, Lance.
- Metrics per run: TTFB, cold/warm p95 latency, bytes/sample, end-to-end steps/s, egress cost ($).
- **FPS is not a KPI** and must not be marketed.
- Every published number ships with raw artifacts + hardware + commit + command. No artifacts → no claim.

## Honest historical constraints (cite, do not invent, do not re-measure)

Source: [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md:544).

- Global shuffle + fixed 4 MiB blocks → whole-block over-fetch (CIFAR-10: 623.5 MB NRA vs 106.3 MB WebDataset).
- Cold cloud manifest/index: 30–150 s (up to 357 s on Imagenette); WebDataset initializes in 2–3 s.
- Imagenette (530 MB) content: LRU over cached blocks → ~6.5 GB redundant egress.
- Local RTX 5090, sequential JPEG: NRA **slower** than WebDataset — do not market FPS. Historical record: [`NRA_BENCHMARK_REPORTS_COMBINED.md`](nra/docs/NRA_BENCHMARK_REPORTS_COMBINED.md).

## Rules

- No synthetic data reads on the ordinary path; recovery APIs stay opt-in.
- Never `unwrap_or_default()` on dataset bytes.
- No benchmark claims without raw artifacts.
- No new subsystems before Phase 2 evidence.

## Required checks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings
cargo test --workspace --exclude nra-python --all-targets
python3 -m compileall nra-python
pytest -q nra-python/tests   # against the built wheel
git diff --check
```

No `--all-features` anywhere; `nra-python` is excluded from Rust clippy/tests by design.

## Expected result format

Report: changed files; which contract item each change touches (ADR reference); regression tests added; exact commands and outcomes; remaining failures; confirmation that zero gated steps executed without explicit user "yes".
