# NRA Next Development Handoff — 2026-09-24 (source 2.7.0)

> **Superseded as canon — 2026-10-05:** session-канон с 2026-10-05 — [`NRA_HANDOFF_NEXT_2026-10-05.md`](NRA_HANDOFF_NEXT_2026-10-05.md); этот файл остаётся историей трекера.
> **CLOSED as tracker — 2026-10-05.** Doc-sync сессии 2026-10-05 закрывает развилку «Remaining / next order — choose ONE» ниже как **документационное действие** (синхронизация docs с кодом); ни один инженерный вариант не выбран и не начат.
> **Не начато и не закрыто:** (1) push / tag `v2.7.0` / PyPI / HF release 2.7.0; (2) Phase 2 slice B; (3) v3 — запрещён (non-goals).
> **Owner-gated остаются открытыми:** P0-02/P0-04 (HF-токен в истории), P0-03 (dirty-дерево → коммиты), QA-B2 TOCTOU-остаток / политика `--force`, Windows runtime (QA-B3/P0-08).
> Разделы «Repository and release state» и «Remaining / next order» ниже — **superseded 2026-10-05**; история этапов аудита сохранена как есть. Актуальный статус: Obsidian [`Project_NRA.md`](../../../4_Spaces/Projects/NRA/Project_NRA.md) и [`NRA_DOC_SYNC_STATUS_2026-09-21.md`](NRA_DOC_SYNC_STATUS_2026-09-21.md) (Delta 2026-10-05).

Supersedes [`NRA_HANDOFF_NEXT_2026-09-21.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-21.md) (kept as a pointer).

## Repository and release state

- Product: **Neural Ready Archive** (NRA) — not "Neural Routing Architecture". Worktree: `/Users/stanislav/Проекты/NRA/nra`, branch `main`, HEAD `63cb53a`.
- Source SemVer: **2.7.0, unpublished** — version strings bumped locally ([`workspace.package.version`](nra/Cargo.toml:14), [`CHANGELOG.md`](nra/CHANGELOG.md) `## [2.7.0] - 2026-09-21` marked "source only").
- Tag `v2.6.0` is **frozen** on `63cb53a`; it was NOT moved and no `v2.7.0` tag exists.
- PyPI latest published version: **1.0.2**. GitHub `origin/main` lags behind the local tree.
- Header axes unchanged: [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2) = 3, [`HEADER_SIZE`](nra/nra-core/src/format.rs:3) = 32.
- **Do not push.** All release actions remain gated (see below).

## What is done

Phase 0 — security/correctness, DONE in code. Contract: [`NRA_ADR_PHASE0_2026-09-21.md`](nra/docs/NRA_ADR_PHASE0_2026-09-21.md).

- CSPRNG 96-bit nonce per block + AAD; legacy `crypto_version = 0` reads keep empty AAD; no dual-try auth oracle.
- Ordinary [`BetaReader::read_file`](nra/nra-core/src/beta_reader.rs:517) is strict: corruption / missing block → `Err`; holographic/zero fallback is opt-in only.
- Encrypted delta append BLOCKed with `InvalidInput`; re-pack via [`BetaWriter`](nra/nra-core/src/beta_writer.rs) is the supported path.
- Bounded allocations; SHM cache default off, opt-in `NRA_SHM_CACHE`, `0o600`; registry tar sanitization; wheel deps/extras fixed; CI fmt/clippy/test gates mandatory in [`ci.yml`](nra/.github/workflows/ci.yml).
- Token LITERALs removed from scratch into env. **Token revoke + git-history purge NOT done** (hygiene step, gated).

Phase 1 — local hygiene, DONE. Contract: [`NRA_ADR_PHASE1_2026-09-21.md`](nra/docs/NRA_ADR_PHASE1_2026-09-21.md).

- Version bump to source 2.7.0 without moving the tag; three version axes documented.
- Legacy [`HttpReader`](nra/nra-registry/src/http_reader.rs:6) deprecated; canon cloud path = `HttpRandomAccess` + `AsyncBetaReader` + `CloudArchive`.
- `publish.yml` / `release.yml` / `sync_hf.yml` require green CI **and** `vars.NRA_PUBLISH == 'true'` (NOT set → no real upload).
- Phase 1 NOT done: physical synchronization of GitHub / PyPI / tag.

Phase 2 slice A — `local-fixture-v1` harness, DONE. Contract: [`NRA_ADR_PHASE2_2026-09-24.md`](nra/docs/NRA_ADR_PHASE2_2026-09-24.md).

- Harness implemented in [`bench/harvest`](nra/bench/harvest/__main__.py): deterministic 32-sample corpus, NRA `plain` + `aes-256-gcm` × `sequential` + `pinned_access` × `cold` + `warm`, schema-validated metrics, artifact catalog, optional-competitor skip contract.
- Tests: [`test_schema.py`](nra/bench/harvest/tests/test_schema.py), [`test_skip_fail.py`](nra/bench/harvest/tests/test_skip_fail.py), [`test_nra_identity.py`](nra/bench/harvest/tests/test_nra_identity.py).
- Run executed: artifact catalog `bench/harvest/artifacts/20260924T121155Z-63cb53a65795/` (7 files: `command.txt`, `git.json`, `hardware.json`, `corpus_manifest.json`, `samples.jsonl`, `runs.jsonl`, `summary.json`).
- Outcome of that run: NRA plain+aes × sequential+pinned_access × cold+warm — all `status: ok`. Competitors `skipped` (absent optional deps). `win_claimed: false`. `comparable: false` (dirty tree). `corpus_digest` `6f469ac8758cbd2f9c9075cb8fb44b425cd21bee50cf69e0fc76164cf5ecebbc`.
- **`comparable: false` means these numbers carry NO product claim. Do NOT copy `steps_per_s` or any metric from this run into README/CHANGELOG/whitepaper/marketing.** Steps per second here is `read_and_verify` wall-clock, NOT FPS and NOT a training step.
- The Phase 2 roadmap exit gate is NOT closed by slice A ([`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md:58)).

## Remaining / next order — choose ONE

1. **Gated 2.7.0 release** — push, tag `v2.7.0`, PyPI, GitHub Release, HF sync. Fully gated; requires explicit user "yes". (Token revoke + git-history purge remains a gated hygiene step.)
2. **Phase 2 slice B** — benchmark on a named dataset, HTTP Range reads, egress bytes → USD from a user-supplied price. megfile only behind `ImportError → skip`; price NOT hardcoded; no CIFAR/Imagenette auto-download. Per ADR §6, slice B is not started until chosen.
3. Do **not** start v3: block-group layout, GPU/GDS, FUSE, MCP, GUI, Poincaré-as-product — non-goals.

## Gated steps (require an explicit user "yes")

`git push` · tag `v2.7.0` · setting/using `vars.NRA_PUBLISH` · PyPI upload · GitHub Release · HF sync · token revoke / git-history purge. Obsidian vault write was authorized **for the 2026-09-24 sync turn only** and is gated again afterwards.

## Phase 2 DoD (reproducible benchmark, unchanged)

- Identical data and identical encryption modes across: NRA, WebDataset/WIDS, Mosaic MDS, LitData, FFCV, Lance.
- Metrics per run: TTFB, cold/warm p95 latency, bytes/sample, end-to-end steps/s, egress cost ($).
- **FPS is not a KPI** and must not be marketed.
- Every published number ships with raw artifacts + hardware + commit + command. No artifacts → no claim. Until `comparable: true`, nothing moves into README/whitepaper.

Slice A DoD checklist (verified): 7 artifact files present; validator silent; `egress_usd` all `null`; no FPS keys; `win_claimed: false`; both NRA modes green on all patterns/passes; missing competitor → `skipped`, not crash; [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2)/[`HEADER_SIZE`](nra/nra-core/src/format.rs:3) undiffed; historical docs undiffed.

## Honest historical constraints (cite, do not invent, do not re-measure)

Source: [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md:544).

- Global shuffle + fixed 4 MiB blocks → whole-block over-fetch (CIFAR-10: 623.5 MB NRA vs 106.3 MB WebDataset).
- Cold cloud manifest/index: 30–150 s (up to 357 s on Imagenette); WebDataset initializes in 2–3 s.
- Imagenette (530 MB) cache thrashing: LRU over cached blocks → ~6.5 GB redundant egress.
- Local RTX 5090, sequential JPEG: NRA **slower** than WebDataset — do not market FPS. Historical record: [`NRA_BENCHMARK_REPORTS_COMBINED.md`](nra/docs/NRA_BENCHMARK_REPORTS_COMBINED.md).

## Architectural audit study — 2026-09-30 (read-only)

- Consolidated plan: [`NRA_AUDIT_PLAN_2026-09-30.md`](nra/docs/NRA_AUDIT_PLAN_2026-09-30.md) — 1351 lines, 177 findings (F000–F176), priorities P0–P3. The architect ran static analysis ONLY: no builds, tests, or remote checks were executed during the study.
- Spot-checked in sources (static reading, no runtime execution): header mismatch [`HEADER_SIZE = 32`](nra/nra-core/src/format.rs:3) vs 64-byte header in [`specification_v1.md`](nra/docs/specs/specification_v1.md:27); residual unchecked manifest slice [`beta_reader.rs:315`](nra/nra-core/src/beta_reader.rs:315) and `expect` on manifest deserialize [`beta_reader.rs:534`](nra/nra-core/src/beta_reader.rs:534); limit drift [`limits.rs:9`](nra/nra-core/src/limits.rs:9) 64 MiB manifest vs [`async_reader.rs:24`](nra/nra-core/src/async_reader.rs:24) 1 GiB vs [`codec.rs:241`](nra/nra-core/src/codec.rs:241) 512 MiB decompressed; `output.join(file_id)` path escapes in [`unpack_archive`](nra/nra-cli/src/main.rs:289) and [`unpack_beta`](nra/nra-cli/src/main.rs:654) (joins at [`main.rs:308`](nra/nra-cli/src/main.rs:308), [`main.rs:672`](nra/nra-cli/src/main.rs:672)). Local CI gates exist in the tree; origin/remote state was NOT verified.
- Proposed execution order (step 1 read-only baseline EXECUTED 2026-10-01 — see "Debug stage" below; steps 3–4 path confinement + parser D6 EXECUTED 2026-10-01 — see "Fix stage" below; plan **[GATED]** marks stay binding): 1) independent debug verifier fixates commit + dirty state and re-runs P0 findings on an isolated copy (original dirty tree untouched; DONE, evidence [`NRA_DEBUG_EVIDENCE_2026-10-01.md`](nra/docs/NRA_DEBUG_EVIDENCE_2026-10-01.md)); 2) urgent token-revoke check BEFORE any push **[GATED]**; 3) path confinement / extraction integrity; 4) parser limits + panic hardening (D6); 5) platform/CI; 6) cloud consistency; 7) reproducible benchmarks (claims only on comparable raw artifacts); 8) normative format spec / quickstart sync.
- Study boundary: implementation NOT authorized. Zero gated actions executed (no push, publish, history rewrite, token rotation). Dirty tree preserved: `git status --porcelain` 98 entries at HEAD `63cb53a` «Release v2.6.0» (verified 2026-09-30).

## Debug stage — 2026-10-01 (baseline + P0/P1 reproduction, DONE, read-only)

Evidence: [`NRA_DEBUG_EVIDENCE_2026-10-01.md`](nra/docs/NRA_DEBUG_EVIDENCE_2026-10-01.md). Independent verifier ran inside `.audit-sandbox/` (rsync copy, no `.git`/`target`); production tree and code untouched; zero gated actions executed.

- Baseline confirmed: HEAD `63cb53a`; `git status --porcelain` 98 dirty entries; `cargo fmt --check`, `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` and `cargo test --workspace --exclude nra-python` all pass; Python 3.13 venv — `pytest nra-python/tests -q` → 84 passed.
- Reproduced live: path traversal (P0-01 zip-slip via evil.tar/evil.zip), parser panic (P0-05, exit 101, [`beta_reader.rs:315`](nra/nra-core/src/beta_reader.rs:315)), decompression bomb (P0-06/F004, peak RSS 1.14 GiB), silent data loss (P0-07: chmod 000 → 0-byte file, symlink loop, append drops `sub/c.txt` and silently overwrites a duplicate id), false verify (P1-08/09: 12 data bit-flips → `check-beta`/`verify-beta` exit 0). Additionally: P1-16 DDP `ZeroDivisionError` (live), P0-09 `as u32` truncation (static), limit drift `limits.rs`/`codec.rs` (static), P0-08 platform-unavailable (no Windows target installed).
- Secrets (redacted, no values): token ABSENT from the working tree; history pattern-grep matches exactly two commits — `63cb53a` (v2.6.0) and `cdeae38` (v2.5.0), details redacted in evidence §2; read-only origin check: HEAD is NOT an ancestor of `origin/main`, no v2.x tags on remote. This is NOT a guarantee of "no leak" and NOT proof of token revocation — no such verification was performed.
- Gating unchanged: any push / publish / tag push / history rewrite BLOCKED until an explicit owner decision; token revoke/rotate is owner-only.
- Next stages: fix packages with regression tests (evidence §5). code-1/code-2/code-3 were DONE on 2026-10-01 — see "Fix stage" below; algo-1 (DDP sampler) DONE on 2026-10-01 — see "DDP fix stage" below; devops-2 local prep DONE on 2026-10-01 (Windows target/runtime and P0-08 POSIX boundary remain NOT proven — see "DevOps stage" below); gated owner steps (token revoke, history purge) untouched — do not report them as done.

## Fix stage — 2026-10-01 (code packages code-1/code-2/code-3, DONE in working tree)

Evidence: [`NRA_FIX_EVIDENCE_2026-10-01.md`](nra/docs/NRA_FIX_EVIDENCE_2026-10-01.md). Debug findings fixed on top of the dirty tree; wire format unchanged (flat V3/V4/V5, varint V6, legacy MsgPack roundtrips pass). No commit / push / history rewrite: `git status --porcelain` = 104 entries (98 original dirty + 6 from this package incl. evidence doc). Zero gated actions; no secrets recorded. The audit is NOT complete.

Findings closed (fix → regression tests):

- F089/F028 (P0-01 zip-slip): [`safe_relative_path`](nra/nra-core/src/limits.rs) in nra-core (Normal-only; rejects ParentDir/RootDir/Prefix/CurDir/NUL/backslash/drive prefixes/empty segments/oversize → InvalidData); validated on convert (tar+zip), in [`BetaWriter::add_file`/`add_prechunked`](nra/nra-core/src/beta_writer.rs:118) (API → `io::Result<()>`), in `collect_files_recursive`, and at unpack (confinement to the output dir).
- F090/F091/F095/F008 (P0-07 silent data loss): walk by `entry.file_type()` without following symlinks; `fs::read(..).unwrap_or_default()` → explicit error with path; recursive append with relative ids; duplicate ids (in-batch and vs archive) rejected before write; duplicate policy in `delta_pack` → `AlreadyExists`.
- F000 (P0-05, D6 class): panic at [`beta_reader.rs:315`](nra/nra-core/src/beta_reader.rs:315) removed (`string_table_start > len` → InvalidData); mmap block slices via `try_from` + `checked_add` + bounds; new [`try_manifest()`](nra/nra-core/src/beta_reader.rs:540) returning `io::Result<&BetaManifest>`; `to_flat_manifest` now fallible.
- F002/F004/F003/F013 (P0-06 OOM/bombs): varint `total_files` bounded by actual data (`try_reserve`, silent truncation removed); streaming zstd manifest decode capped at `MAX_MANIFEST_DECOMPRESSED` (64 MiB, new in `limits.rs`); LZ4 size-prefix checked BEFORE allocation; single `MAX_UNCOMPRESSED_BLOCK` from `limits.rs` (8x limit drift eliminated).
- F009 (P0-09): all writer `as u32` → `u32::try_from` → InvalidInput; `original_size > MAX_FILE_ORIGINAL` rejected at write.
- F092/F093 (P1-08/09): `check-beta` returns non-zero exit on corrupted chunks/files; `verify-beta` recomputes BLAKE3 of single-chunk file contents, collects ALL failures (not the first), checks chunk-table coverage, exit≠0 on any failure; "100% healthy" printed only on a clean report. verify covers content INTEGRITY (BLAKE3/CRC), NOT authenticity — no cryptographic signature exists in the format; the output header states this.

Checks executed (final run 2026-10-01, all exit 0): `cargo fmt --all --check`; `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`; `cargo test --workspace --exclude nra-python` → **151 passed, 0 failed** (112 core lib + **12 new `security_p0`** + **7 new `security_cli`**); `cargo check -p nra-core -p nra-cli --all-targets`.

Explicitly NOT done / limitations:

- **Python pytest was NOT run** (maturin build requires a venv context; the Rust side of this package is covered by cargo tests only).
- **P0-02/P0-04 remain (GATED, owner-only)**: HF token in v2.5.0/v2.6.0 history; "no push of tags/main" rule; filter-repo decision. Untouched.
- **P0-03 remains**: working tree still uncommitted (the commit decision belongs to the owner; task rules forbade commit).
- **P0-08 remained open at fix time**: Windows build (`shm_cache`/`gpu_direct` without `cfg(unix)`, F061 class) not fixed — no Windows target on this machine; devops-2 local prep followed on 2026-10-01 (see "DevOps stage" below; Windows/POSIX boundary still NOT proven).
- **P1-16 remained open at fix time**: DDP ZeroDivision in [`pytorch_ddp.py`](nra/nra-python/nra_datasets/pytorch_ddp.py:111) (Python side, algo-1 package) — CLOSED on 2026-10-01, see "DDP fix stage" below.
- **Multi-chunk verify limitation**: multi-chunk files are verified by block CRC + size only, not per-block BLAKE3 (one hash per chunk in multi-chunk manifest V2); single-chunk flat/varint files are verified fully.
- macOS cannot enforce `O_NOFOLLOW` via openat2. At fix time, extraction confinement removed pre-existing entries (incl. symlinks) before write — superseded 2026-10-01 by the QA-B2 fail-closed policy (see "QA stage"): pre-existing regular files and leaf-symlinks now abort extraction instead of being removed; the TOCTOU window remains a documented remainder.
- Internal API breaks (all callsites updated): `BetaWriter::add_file/add_prechunked → io::Result<()>`, `VarintManifest::to_flat_manifest → io::Result<FlatManifest>`, new `BetaReader::try_manifest`.

## DDP fix stage — 2026-10-01 (P1-16/F071, DONE in working tree)

Evidence: [`NRA_DDP_FIX_EVIDENCE_2026-10-01.md`](nra/docs/NRA_DDP_FIX_EVIDENCE_2026-10-01.md). Baseline `63cb53a`; dirty tree preserved (104 → 107 `git status --porcelain` entries; no reset/stash/clean/revert/commit/push). Zero gated actions.

- **P1-16/F071 CLOSED:** DDP `ZeroDivisionError` eliminated — [`NRADistributedSampler`](nra/nra-python/nra_datasets/pytorch_ddp.py) builds one global epoch order first, pads (or truncates on `drop_last=True`) globally, then strides `order[rank::world_size]`; explicit validation `world_size > 0`, `0 <= rank < world_size`; `RuntimeError` instead of internal assert. Pure-Python fallback in [`pure_python_reader.py`](nra/nra-python/nra_datasets/pure_python_reader.py) got `permutation()` + the same validation. Native [`sampler.rs`](nra/nra-core/src/sampler.rs): `shard` / `shard_block_window` / `remaining_indices` now return `Result` with `SamplerError`; FFI in `nra-python/src/lib.rs` translates it to `ValueError` (invalid args can no longer reach `step_by(0)` panic). Regression tests in [`test_ddp_sampler.py`](nra/nra-python/tests/test_ddp_sampler.py): `N=0`, `N<world_size`, indivisible `N`, `drop_last`, seed/epoch/shuffle oracle, invalid Python/FFI/fallback args, determinism.
- Checks (exit codes in evidence §4): targeted `pytest nra-python/tests/test_ddp_sampler.py -q` → **96 passed**; full suite `pytest nra-python/tests -q` → **170 passed, 1 warning** (pre-existing PyTorch read-only buffer warning in `pytorch.py:1244`, unrelated to F071); `cargo test -p nra-core sampler::tests --lib` → **14 passed, 0 failed**; `cargo test --workspace --exclude nra-python` exit 0 (core 115 passed); fmt / `cargo check -p nra-python` / clippy exit 0 (63 pre-existing clippy warnings in `nra-python/src/lib.rs`, unrelated, not fixed as cleanup).
- Limitations: Python lint (ruff/flake8) NOT run (both absent in the venv); no throughput/latency/RSS benchmark for the sampler — no performance claims; Windows target and Python 3.14 build not run; padding may repeat samples between ranks — that is the target DistributedSampler semantics, not a non-overlap guarantee. Environment: Python 3.13.7 venv `.audit-sandbox/nra/nra-python/.venv-audit` (PyO3 0.22 limitation vs system Python 3.14).

## DevOps stage — 2026-10-01 (P0-08/P0-03 local prep, partial DONE)

Evidence: [`NRA_DEVOPS_EVIDENCE_2026-10-01.md`](nra/docs/NRA_DEVOPS_EVIDENCE_2026-10-01.md). Only the CI/release layer changed; no publish/commit/push/history-rewrite, no secret values printed, no `cuda`/`ebpf`/`gds`/`sqpoll` enabled.

- Changed: [`release.yml`](nra/.github/workflows/release.yml) — Windows release build now runs `--no-default-features` (nra-cli default features include Unix-only FUSE); Linux keeps default features; publish job stays gated by `vars.NRA_PUBLISH == 'true'` and requires green CI/build jobs. [`ci.yml`](nra/.github/workflows/ci.yml) — whitespace check added; the workflow stays Linux-only so an unproven Windows matrix does not fake Windows runtime evidence.
- Local Rust gates green (all exit 0 on macOS arm64): `cargo fmt --all -- --check`; `cargo check --workspace --exclude nra-python`; `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`; `cargo test --workspace --exclude nra-python --all-targets` (117 core + 12 security + rest); `cargo build --release -p nra-cli --no-default-features`; YAML parse of all 5 workflows; `git diff --check`.
- **NOT proven:** Windows target/runtime — `x86_64-pc-windows-msvc` is not installed and was not installed; probe `cargo check -p nra-core --target x86_64-pc-windows-msvc --no-default-features` exited 101; the WASM probe (exit 101, `reqwest::blocking`/tokio/fuser/pkg-config blockers) is NOT a Windows proof. **P0-08 POSIX boundary NOT closed:** [`lib.rs`](nra/nra-core/src/lib.rs) and [`shm_cache.rs`](nra/nra-core/src/shm_cache.rs) still use POSIX shared-memory API without `cfg(unix)` — a separate code package + owner review is required.
- **P0-03 NOT closed:** the tree remains dirty; green local checks do not prove a clean checkout of HEAD reproduces the fixes (`limits.rs` is absent from HEAD). Commit splitting on an agreed branch is the owner's step.
- Owner-only / external steps (untouched): Windows runner or installed target with a real `cargo check`/build; secret gate before any push (token history/revoke/filter-repo); read-only verification of remote workflows/settings; no `cuda`/`ebpf`/`gds`/`sqpoll` without Linux hardware/toolchain evidence.

## QA stage — 2026-10-01 (independent acceptance + QA-fix, DONE in working tree)

Evidence: [`NRA_QA_EVIDENCE_2026-10-01.md`](nra/docs/NRA_QA_EVIDENCE_2026-10-01.md) (independent acceptance) and [`NRA_QA_FIX_EVIDENCE_2026-10-01.md`](nra/docs/NRA_QA_FIX_EVIDENCE_2026-10-01.md) (fix). Baseline `63cb53a`; dirty tree preserved (`git status --porcelain` = 109 entries before and after the turn: production changes landed on already-dirty files). Zero gated actions; no reset/stash/clean/revert/commit/push.

- **QA-B1 CLOSED (P1, verify-beta false positive on embedding files):** writer and verify now share one canonical hash input — [`canonical_bytes`](nra/nra-core/src/dedup.rs:109) (non-embedding → raw bytes; embedding → transposed bytes; misaligned embedding → `InvalidData`, no silent fallback) with [`is_embedding_id`](nra/nra-core/src/bit_slicer.rs:102) as the single extension rule. `chunk_data_raw`/`chunk_data`/`ChunkStore::ingest` became fallible (`io::Result`); all callsites updated ([`beta_writer.rs:118`](nra/nra-core/src/beta_writer.rs:118), `delta.rs`, `stream_writer.rs`, pack-beta and convert batches in [`nra-cli/src/main.rs`](nra/nra-cli/src/main.rs:493) and `converter.rs`). The single-chunk verify branch ([`main.rs:975`](nra/nra-cli/src/main.rs:975)) hashes the same canonical input as the writer. Wire format unchanged. Regression: 4 unit tests in `dedup.rs` + 4 new CLI tests in `security_cli.rs` (7 → 14).
- **QA-B2 CLOSED (P2, silent overwrite on extraction):** [`write_confined_file`](nra/nra-cli/src/main.rs:279) is now fail-closed — pre-existing regular file → `io::ErrorKind::AlreadyExists` (exit≠0, user file preserved byte-for-byte); pre-existing leaf-symlink → explicit refusal (symlink and its target untouched). Parent-symlink/traversal/abs/Windows-path protection unchanged. Re-extraction now fails deterministically instead of silently succeeding; a `--force` policy remains an owner decision. **TOCTOU remainder stays documented:** the window between `symlink_metadata`/`canonicalize` and `fs::write` is not closed (no openat2 on macOS); threat model remains "trusted local output dir"; full fix = Linux openat2 (owner/backlog).
- Checks (all exit 0, final run 2026-10-01): `cargo fmt --all -- --check`; `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`; `cargo test --workspace --exclude nra-python` → **168 passed** (core lib 121 [117+4 canonical], security_p0 12, security_cli 14 [7+7], integrity 4, v2_features 4, e2e_server 2, registry-server 6, tensor 1). Targeted: `cargo test -p nra-core --lib canonical` → 4 passed; `cargo test -p nra-cli --test security_cli` → 14 passed. Python side unaffected (`nra-python` calls `BetaReader::read_file`, not `chunk_data*`), so no pytest re-run was required.
- **Disk-full incident, out of the git tree:** a separate disk filled to 100% (os error 28) during the run; only the recoverable cache `target/debug/incremental` (2.7 GiB) was deleted. Working tree and git history untouched.
- **Explicitly NOT closed by this turn:** QA-B3/P0-08 — Windows compile fail from `shm_cache` (`libc::shm_open`/`shm_unlink`/`mmap`) and the `gpu_direct` fallback branch (`posix_memalign`); a real `cargo check --target x86_64-pc-windows-msvc` requires `rustup target add` (owner/network). QA-B4 (backlog) — multi-chunk verify-beta still checks block CRC+size only, no per-chunk BLAKE3. Owner-only: P0-02/P0-04 (HF token in v2.5.0/v2.6.0 history → revoke + filter-repo), P0-03 (split the dirty tree into commits), QA-B2 `--force` re-extraction policy, Windows target.

## QA-B4 fix stage — 2026-10-01 (multi-chunk per-chunk BLAKE3 in verify-beta, DONE in working tree)

Evidence: [`NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md`](nra/docs/NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md). Baseline `63cb53a`; dirty tree preserved (109 → 110 `git status --porcelain`; the +1 untracked `docs/NRA_DEVELOPER_SYSTEM_PROMPT.md` appeared outside this turn and was not touched; the evidence doc was added). No reset/stash/clean/revert/commit/push/history-rewrite; zero gated actions.

- **QA-B4 CLOSED (macOS-verified):** verify-beta now re-computes per-chunk BLAKE3 for multi-chunk files. [`read_chunk`](nra/nra-core/src/beta_reader.rs:1314) became `pub` (body unchanged; block CRC still checked in `get_or_load_block`); the verify-beta Phase 1b branch ([`main.rs:991`](nra/nra-cli/src/main.rs:991)–[1092](nra/nra-cli/src/main.rs:1092)) canonicalizes input via the shared QA-B1 `canonical_bytes` helper, then: flat manifest (exactly 1 chunk) → BLAKE3 of the whole canonical stream vs `chunks[0]`; MsgPack manifest → loop over `file_record.chunks`: `read_chunk(hash)` → BLAKE3 vs expected hash + byte-wise segment check against the canonical stream, with recipe/payload divergence detection (chunk overlap/shortfall, `checked_add` at the boundary). All failures aggregate into `hash_failures` → non-zero exit (F093 semantics preserved); CRC/size checks untouched. Success message states "per-chunk BLAKE3" ([`main.rs:1147`](nra/nra-cli/src/main.rs:1147)). Wire format unchanged.
- **Honest limits:** full-file authenticity is NOT claimed — the wire format stores no whole-file hash; adding one requires an ADR + manifest migration (owner). Flat manifest has no chunk_table by construction. Canonicalization requires the whole file in memory (2× size for embedding, 1× for plain — as before); otherwise bounded: file checked against `MAX_FILE_ORIGINAL`, canonical Cow, one chunk at a time (`read_chunk` ≤ 64 KiB CDC), no reconstructed-file accumulation.
- Regression: +5 tests in [`security_cli.rs`](nra/nra-cli/tests/security_cli.rs:686) — multichunk plain (300 KiB LCG, recipe>1) and embedding (200k f32 `.emb`, transposed) verify pass; corrupted compressed block of the first/middle/last chunk → 3× fail; truncated tail (−1 KiB) → fail (no silent success); payload replaced with a consistent CRC32 → fail specifically from the BLAKE3 branch (`content hash mismatch`). Red-Green confirmed: revert of the per-chunk branch → **3 FAILED**; restore → 19 passed.
- Checks (all exit 0): `cargo fmt --all -- --check`; `CARGO_INCREMENTAL=0 cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`; `CARGO_INCREMENTAL=0 cargo test --workspace --exclude nra-python` → **169 passed** (security_cli 14 → 19); targeted `cargo test -p nra-cli --test security_cli` → 19 passed.

## Final Quality Gate — 2026-10-01 (independent acceptance after QA-B4: CONDITIONAL PASS)

Evidence: [`NRA_FINAL_QA_EVIDENCE_2026-10-01.md`](nra/docs/NRA_FINAL_QA_EVIDENCE_2026-10-01.md). All checks are fresh runs 2026-10-01 19:54–19:58 MSK at HEAD `63cb53a`; executor reports were used only as a scope map. Dirty tree = **111** `git status --porcelain` entries (88 modified, 23 untracked), identical before and after; production code, documentation (except the evidence file) and history untouched; no reset/stash/clean/revert/commit/push; all shell/tests via memo_exec.

- **Verdict: CONDITIONAL PASS.** All locally automatable gates are green on fresh runs. The condition: open blockers not closable without owner-only actions (Windows target, HF token, dirty-tree split) and unclosed feature gaps (QA-B3 Windows compile-fix, QA-B2 policy). **The audit is NOT declared complete.**
- Fresh checks (all exit 0): `cargo fmt --all -- --check`; `CARGO_INCREMENTAL=0 cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` (0 warnings-as-errors); `CARGO_INCREMENTAL=0 cargo test --workspace --exclude nra-python` → **169 passed, 0 failed** (core 121, security_cli 19, security_p0 12, integrity 4, v2_features 4, e2e_server 2, registry-server 6, tensor 1); targeted `cargo test -p nra-cli --test security_cli` → 19 passed; `pytest bench/harvest/tests -q` → **16 passed**; `pytest nra-python/tests -q` → **170 passed, 1 warning** (pre-existing PyTorch read-only buffer at `pytorch.py:1244`, not masked); `cargo test -p nra-core sampler::tests --lib` → 14 passed; `rustup target list --installed` → only `aarch64-apple-darwin` + `wasm32-wasip1` (no Windows pass claimed).
- **Closed (fresh, macOS-verified):** QA-B1 (embedding false positive — `verify_beta_passes_on_valid_embedding_archive` ok), QA-B4 (multi-chunk BLAKE3 — 5 contract tests, evidence §3), P1-16/F071 (DDP sampler — Rust 14 passed + Python 170 passed).
- **QA-B2 PARTIALLY CLOSED:** fail-closed tests green (`unpack_refuses_to_overwrite_existing_file/_leaf_symlink`); the TOCTOU remainder and the `--force`/re-extraction policy remain open (owner decision).
- **Open:** the QA-B3 code fix is NOT applied — `shm_cache` is still `#[cfg(not(target_family = "wasm"))]` with `libc::shm_open` ([`shm_cache.rs:137`](nra/nra-core/src/shm_cache.rs:137)), and the `gpu_direct` fallback ([`gpu_direct.rs:66`](nra/nra-core/src/gpu_direct.rs:66), `posix_memalign`) is gated `not(wasm)` instead of `not(unix)` → Windows compile fail expected (static finding; a real check is impossible locally). P0-08 owner-only (no Windows target installed). P0-02/P0-04 owner-only (HF token revoke + `git filter-repo`, outside the machine). P0-03 owner-only (111 dirty entries; all fixes exist only in the working tree; gates on a clean checkout pending). Full-file authenticity not claimed (needs ADR).

## Audit status after sync — 2026-10-01

Closed in the working tree: fix packages code-1/2/3 (see "Fix stage"), P1-16/F071 DDP (see "DDP fix stage"), devops-2 local prep (see "DevOps stage"), QA-B1 (canonical embedding hash in verify-beta) and QA-B2 (fail-closed extraction overwrite; policy remainder open) (see "QA stage"), QA-B4 (multi-chunk per-chunk BLAKE3 in verify-beta; see "QA-B4 fix stage"). Final Quality Gate verdict: **CONDITIONAL PASS** on fresh runs — fmt/clippy exit 0, cargo tests **169 passed**, pytest **170 passed**, harvest bench **16 passed** (see "Final Quality Gate"). **NOT closed / NOT proven:** the audit as a whole is NOT complete; QA-B3/P0-08 (Windows compile of `shm_cache`/`gpu_direct` + a real Windows target check, owner-only), QA-B2 remainder (TOCTOU window + `--force` re-extraction policy, owner decision), P0-02/P0-04 (gated, owner-only: token in v2.5.0/v2.6.0 history), P0-03 (owner commits + gates on a clean checkout; 111 dirty entries), remote state (owner read-only check). Do not report the audit as complete.

## Rules

- No synthetic data reads on the ordinary path; recovery APIs stay opt-in.
- Never `unwrap_or_default()` on dataset bytes.
- No benchmark claims without raw artifacts; no claims at all while `comparable: false`.
- No new subsystems before Phase 2 evidence.

## Required checks

```bash
cargo fmt --all -- --check
cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings
cargo test --workspace --exclude nra-python --all-targets
python3 -m pip install maturin pytest
maturin build --release -m nra-python/Cargo.toml -i python3
python3 -m pip install nra-python/dist/*.whl
python3 -c "import nra"
python3 -m compileall nra-python bench/harvest
python3 -m pytest -q nra-python/tests
python3 -m pytest -q bench/harvest/tests
python3 -m bench.harvest --out bench/harvest/artifacts
git diff --check
```

No `--all-features` anywhere; `nra-python` is excluded from Rust clippy/tests by design. The harvest pytest suite and one harness run are mandatory since slice A. Harness stays out of [`ci.yml`](nra/.github/workflows/ci.yml).

## Expected result format

Report: changed files; which contract item each change touches (ADR reference); regression tests added; exact commands and outcomes; remaining failures; confirmation that zero gated steps executed without explicit user "yes".
