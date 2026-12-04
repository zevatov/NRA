# NRA Next Handoff — 2026-12-04 (Stage 1: R&D Closeout & GitHub Repositioning → Future Stage 2: ITMO)

> **Supersedes:** [`NRA_HANDOFF_NEXT_2026-10-06.md`](NRA_HANDOFF_NEXT_2026-10-06.md) (L1/L2/L3 product release pipeline is **cancelled**).
> **Canonical Roadmap:** [`NRA_ROADMAP_2026-12-04.md`](NRA_ROADMAP_2026-12-04.md)
> **Prompt for New Chat:** [`NRA_SESSION_PROMPT_2026-12-04.md`](NRA_SESSION_PROMPT_2026-12-04.md)
> **Security Rules:** [`SECURITY.md`](../SECURITY.md)

---

## 1. Strategic Decision Taken by Owner (2026-12-04)

Owner reviewed full audit of local Git, GitHub, PyPI, Obsidian, real cloud/GPU test findings, and late-2026 competitors and approved:

- **NOW (Stage 1 — execute in the new chat):** End active product development and support of the `.nra` archive format (**EOL / Maintenance Frozen → Research Prototype & Systems Postmortem**). Clean up the repo, commit verified local security hardening (`2.7.0` final research snapshot), rewrite `README.md` / `README_RU.md` to honestly document what was built, why active format support ended (rapid AI ecosystem evolution: Lance v2 / Blob v2, HF Xet + Parquet CDC, LitData + Fernet, WebDataset/wids, MosaicML Streaming, Vortex/Icechunk), what real cloud/NVIDIA tests revealed, and update GitHub `zevatov/NRA` accordingly.
- **FUTURE (Stage 2 — deferred, DO NOT start now):** Use NRA's architecture, empirical over-fetch/cache-thrashing findings, and `bench/harvest` harness as the foundation for an **ITMO academic research project** (НИР / курсовая / ВКР).

**Nothing in Stage 1 was executed in the 2026-12-04 planning chat** — only roadmap, handoff, session prompt, doc-sync, and Obsidian cards were updated. The new chat executes Stage 1 step-by-step.

---

## 2. Verified Current Baseline Snapshot (2026-12-04)

### Local Repository (`/Users/stanislav/Проекты/NRA/nra`)
- **Branch / HEAD:** `main` at `a2a98a2` (`a2a98a233db4a9f60149e01782a556eddacb3f3f`), local tag `v2.6.0` (`d5e65fe` → `a2a98a2`).
  - Note: local history was rewritten on 2026-10-06 via `git-filter-repo` (`HF` literal → `REDACTED_HF_TOKEN`, 0 pattern matches across worktree/index/commits/stash/reflog). Old commit `63cb53a` is unreachable — never reference it as HEAD.
- **Working tree:** **120 dirty entries** (`git status --porcelain`: 88 `M`, 1 `MM` [`SECURITY.md`], 31 `??` — includes all Phase 0/1 security hardening, audit fixes `QA-B1/B2/B4`, DDP `P1-16`, `bench/harvest` slice A, new gated workflows, and 2026-12-04 closeout canon docs).
- **Local vs Remote Git divergence:**
  - `origin/main` = `f4479a9` (`Merge pull request #1 from zevatov/dev`, pushed `2026-10-01T09:43:59Z`, actual code is legacy May 2026 `dev` `65e69a4`).
  - `origin/dev` = `65e69a4` (2026-05-01).
  - Local `main` vs `origin/main` = **45 commits ahead / 1 commit behind** (merge-base `65e69a4`). They are diverged trees.
  - Local tags: `v1.0.2`, `v1.0.3`, `v2.0.0`, `v2.0.1`, `v2.1.0`, `v2.2.0`, `v2.3.0`, `v2.5.0`, `v2.5.1`, `v2.5.2`, `v2.6.0`.
  - Remote GitHub tags: **only `v1.0.2` and `v1.0.3`**.
- **Nested repo:** `nra/nra-gui` has its own `.git` pointing to private `zevatov/nra-manager-pro` (1 commit `6f53c22` from 2026-04-29; 3 deleted files locally). Do not accidentally stage it as a submodule or publish private GUI code.
- **Disk usage (~9.5 GB in `nra/` + sibling scratch):**
  - `nra/target/` = **6.8 GB** (reclaimable)
  - `nra/nra-python/.venv/` = **2.3 GB** (reclaimable)
  - `nra/.fonts/` (186 MB) + `nra/.fonts_clean/` (7.5 MB) = **~193 MB** (tracked in git — bloat!)
  - `nra/.git/` = **139 MB** pack (inflated primarily by `.fonts*` and `docs/assets*`)
  - `nra/docs/assets/` (32 MB) + `nra/docs/assets_old/` (31 MB) = **63 MB** (duplicated assets)
  - Sibling audit leftovers outside `nra/`: `/Users/stanislav/Проекты/NRA/.audit-sandbox/` and `/Users/stanislav/Проекты/NRA/.agit-tmp/` (Oct 1 audit sandboxes, reclaimable).

### Public Footprint (Verified 2026-12-04)
- **GitHub `zevatov/NRA`:** Public, MIT, **1 star** (owner), **0 forks**, **0 issues**, **0 PRs**, **0 watchers**. Traffic (last 14 days, Nov 20 – Dec 3): **1 unique view**, 24 bot clones. Live README is still the **May 2026 `v1.0.3` hype README** with broken `food-101.nra` (404) and `cargo install nra-cli` (404).
- **GitHub Actions on `origin`:** Still running old ungated `publish.yml` (publishes on any `v*` tag). New gated workflows (`ci.yml` + `vars.NRA_PUBLISH` guard) exist ONLY in the local uncommitted tree.
- **PyPI `nra`:** Only **1.0.2** (2026-04-29, 1 wheel `cp313-macosx_11_0_arm64` + sdist). Downloads: **18/month** (3/week, 0/day — mirror/bot baseline).
- **Hugging Face:** `zevatov/nra-benchmarks`, `zevatov/nra-food101`, `zevatov/nra-cifar10` exist externally; `food-101.nra` referenced in old README returned 404 in Sept audit.

---

## 3. Verified Technical Facts for the Postmortem README (Do NOT Invent Numbers)

All numbers below are verified from repo docs, audit evidence, and source code and are safe to cite honestly in the new `README.md` / `README_RU.md`:

### What Actually Works & Was Hardened (Local 2.7.0 Snapshot)
- **Core format (`FORMAT_VERSION = 3`, `HEADER_SIZE = 32`):** Rust workspace (`nra-core`, `nra-cli`, `nra-python`, `nra-registry`, `nra-registry-server`, `nra-tensor`), FastCDC chunk deduplication (`dedup.rs`), Zstd/LZ4 solid-block compression (`codec.rs`), AES-256-GCM per-block encryption with CSPRNG 96-bit nonces and AAD `NRA1 || uuid || block_offset` (`crypto.rs`), HTTP Range async streaming (`async_reader.rs`, `CloudArchive`), SplitMix64 deterministic sampler (`sampler.rs`), `bench/harvest` reproducible harness (`local-fixture-v1`).
- **Security Audit & Hardening (2026-09-30 → 2026-10-01):** Full 177-finding audit (`NRA_AUDIT_PLAN_2026-09-30.md`). Closed locally on macOS:
  - Zip-slip path confinement (`P0-01`, `safe_relative_path`, fail-closed extraction `QA-B2`).
  - Parser OOM / panic / decompression bomb bounds (`P0-05`, `P0-06`, unified `limits.rs`).
  - Silent data loss on unreadable files / symlink loops / u32 truncation (`P0-07`, `P0-09`).
  - `verify-beta` integrity with canonical embedding & per-chunk BLAKE3 checks (`QA-B1`, `QA-B4`).
  - DDP `ZeroDivisionError` & FFI panic fixes (`P1-16`).
  - Local Quality Gate (2026-10-01, macOS arm64): **169 Rust tests passed, 170 Python tests passed, 16 harvest tests passed** (`fmt` and `clippy -D warnings` green; Windows runtime `QA-B3/P0-08` remained unverified).

### Empirical Failures & Architectural Root Causes (Why Format Support Ended)
1. **Cloud Over-Fetch & Cache Thrashing (June 2026 HF Streaming Tests — [`ПЛАН_v2x.md`](ПЛАН_v2x.md#L536-L578), [`README.md`](../README.md#L90-L118)):**
   - **CIFAR-10 (113 MB NRA / 194 MB TAR):** global shuffle downloaded **623.5 MB** vs WebDataset **106.3 MB** (~5.9× egress).
   - **Imagenette (~530 MB, v2.5.1):** block cache capped at `64 × 4 MB ≈ 256 MB` caused LRU/FIFO thrashing → **~6.5 GB** downloaded (~12× dataset size, 40 min, aborted).
   - **Post-fix v2.6.0 / v2.6.2 cold epochs:** Imagenette still fetched **737.2 MB** (NRA Base, 1.46×), **1026.3 MB** (Markov, 2.03×), **1004.0 MB** (Full Stack, 1.99×) vs WebDataset **600.3 MB**; Speech Commands (44.5 MB archive) fetched **335.8 MB (7.5×)**.
   - **Cold manifest init latency:** **30–150 s (up to 357 s on Imagenette)** vs **2–3 s** for WebDataset.
   - **Feature overhead:** "Full Stack" (Markov + Threaded + Hot Cache) was **2–2.7× slower** than plain NRA Base on 5/6 datasets in hot epochs.
2. **NVIDIA RTX 5090 Blackwell (Clore.ai) Tests ([`NRA_BENCHMARK_REPORTS_COMBINED.md`](NRA_BENCHMARK_REPORTS_COMBINED.md#L44-L107)):**
   - **Wikiart (1.3 GB JPEG):** WebDataset 285.6 FPS, TFRecord 174.3, Arrow 168.6, Raw 166.9 vs **NRA v6.0 = 135.4 FPS** (TTFB 0.96 s vs 0.39 s).
   - **Mixed (JPEG+TXT+FLAC):** TFRecord 481.2, WebDataset 436–474, Arrow 464.6, Raw 431.7 vs **NRA v6.5 = 386.4 Cold / 376.2 Warm** (TTFB 0.63 s vs 0.27 s).
   - **Operational friction:** `NRACloudDataset` `num_workers > 0` CPython GIL socket deadlocks; Cloudflare HTTP 429 from parallel prefetch; `cuda`/`gds` features in `nra-core/Cargo.toml` are empty stubs falling back to CPU Rayon.
3. **Unresolved Architectural Root Causes in 2.7.0 Code:**
   - `nra-core/src/sampler.rs:167,189`: file-level sharding (`skip(rank).step_by(world_size)`) sends samples from the same solid block to every worker → egress multiplies by worker count.
   - `nra-python/src/lib.rs:611` + `nra-core/src/async_reader.rs:41,284-290`: whole-epoch prefetch (`next_block_offsets(&refs, refs.len())`) without consumer cursor over a 64-block FIFO (`order.remove(0)`) evicts prefetched blocks before reading.
   - Manifest is unencrypted and unauthenticated (leaks filenames, sizes, unkeyed BLAKE3 hashes — cannot serve "untrusted storage" use-case without format/manifest crypto redesign).
   - Solid-block granularity (`256 KiB`–`8 MiB`) fundamentally penalizes single-sample random HTTP Range reads.
4. **Late-2026 Industry Landscape (Why Continuing Is Irrational):**
   - **Lance v2 (Blob v2)** on Hugging Face Hub (`hf://`), **Hugging Face Xet + Parquet CDC**, **Lightning LitData (+ Fernet encryption)**, **WebDataset + wids**, **MosaicML Streaming (`.mds`)**, **ArrayRecord + Grain**, **Vortex**, **Icechunk + Zarr v3**.

---

## 4. Exact Execution Plan for the New Chat (Stage 1)

Execute in strict order. **Pause and ask for explicit owner `"yes"` before EVERY `[GATED]` action.**

### Phase A — Pre-Flight & Owner Decisions (Start Here!)
1. Run read-only check (`git status --short | wc -l`, `git branch -vv`, `git remote -v`) to confirm baseline matches this handoff (`HEAD a2a98a2`, 120 dirty entries).
2. Confirm with the owner (one compact checklist of decisions before mutating Git/GitHub):
   - **Q1 (Security):** Has the old leaked HF token been revoked on `https://huggingface.co/settings/tokens`? Should the 120-char Keychain entry `nra-huggingface` be left alone or removed/re-created by owner?
   - **Q2 (Git bloat cleanup):** Remove `.fonts/` (186 MB) + `.fonts_clean/` (7.5 MB) + `docs/assets_old/` (31 MB) + duplicate `README 2.md`/`README_RU 2.md`/`README_v2_draft.md`/`test_theme.*` **only in the closeout commit**, OR also strip `.fonts*` from local git history via one deliberate `git-filter-repo` pass so GitHub `.git` pack shrinks from ~139 MB to < 50 MB? *(Recommended: clean history pass after creating a local `git bundle` backup.)*
   - **Q3 (GitHub `main` strategy):** Preserve current GitHub `origin/main` (`f4479a9`) as branch `archive/v1-legacy`, then push the clean `2.7.0` closeout history (with gated CI workflows and honest Postmortem README) to `main` (force-with-lease on `main`, never pushing old `v2.x` tags)? Also delete stale `dev` branch?
   - **Q4 (Archive state & side repos):** After CI passes on updated `main`, run `gh repo archive zevatov/NRA` immediately (can unarchive later for ITMO Stage 2) OR keep unarchived read-only? Archive private `zevatov/nra-manager-pro`? Leave PyPI `1.0.2` with README EOL warning?
   - **Q5 (Local disk cleanup):** Delete `nra/target/` (6.8 GB), `nra/nra-python/.venv/` (2.3 GB), `../.audit-sandbox/`, `../.agit-tmp/` after backup + GitHub push succeed?

### Phase B — Backup & Local Closeout Prep (Autonomous once Q1–Q5 confirmed)
3. Create safety bundle outside repo:
   `git bundle create /Users/stanislav/Проекты/NRA/nra-pre-closeout-backup-2026-12-04.bundle --all`
4. Clean repo junk from working tree (`README 2.md`, `README_RU 2.md`, `README_v2_draft.md`, `test_theme.*`, `test_charts.py`, `.fonts/`, `.fonts_clean/`, `docs/assets_old/`), update `.gitignore`. Do NOT touch `nra-core` / `nra-cli` / `nra-python` logic.
5. Rewrite public closeout docs (EN + RU parity):
   - [`README.md`](../README.md) — Archived Research Prototype & Systems Postmortem (EOL Dec 2026, why format support ended, what was built, verified empirical findings from §3, recommended 2026 alternatives, ITMO academic future note, PyPI 1.0.2 legacy warning).
   - [`README_RU.md`](../README_RU.md) — full Russian equivalent of `README.md`.
   - [`SECURITY.md`](../SECURITY.md) — mark End-of-Life / Archived (no active security maintenance), remove internal owner notes/local paths, note 2.7.0 source vs legacy PyPI 1.0.2.
   - [`CHANGELOG.md`](../CHANGELOG.md) — add `2.7.0 (2026-12-04) — Final Research Snapshot (EOL / Archived)` entry.
6. Verify local green gates BEFORE committing (no `--all-features`):
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`
   - `cargo test --workspace --exclude nra-python --all-targets`
   - `python3 -m pytest -q bench/harvest/tests`
   - `git diff --check`
   - Secret scan: verify 0 matches for `hf_[A-Za-z0-9]{20,}` across working tree and git history.
7. Commit local changes cleanly in logical commits (e.g., 1. Phase 0/1 security hardening & tests, 2. `bench/harvest` & gated CI workflows, 3. Repo cleanup & EOL Postmortem README/docs).
8. Optional **[GATED, per Q2]**: strip `.fonts/` & `.fonts_clean/` from local git history via `git-filter-repo`, verify `git count-objects -vH` (< 50–60 MiB) and 0 secret matches.

### Phase C — GitHub Sync & Repositioning **[GATED]**
9. Confirm `vars.NRA_PUBLISH` is unset on GitHub and do NOT push any `v2.*` tags.
10. Push backup branch `archive/v1-legacy` from `origin/main` (`f4479a9`), then push updated `main` to `origin`.
11. Wait for GitHub Actions `CI` on `main` to complete green (`gh run list` / `gh run watch`).
12. Update GitHub repo description & topics via `gh repo edit zevatov/NRA`.
13. Per Q4: archive `zevatov/NRA` (`gh repo archive zevatov/NRA`) and/or `zevatov/nra-manager-pro`, delete stale `dev` branch if approved.

### Phase D — Local Cleanup & Obsidian Final Sync **[GATED]**
14. Per Q5: remove `nra/target/`, `nra/nra-python/.venv/`, `../.audit-sandbox/`, `../.agit-tmp/` (~9.1+ GB freed).
15. Update Obsidian:
    - `/Users/stanislav/AI_NOTES/4_Spaces/Projects/NRA/Project_NRA.md` — record Stage 1 DONE, final GitHub commit hash, archive status, switch tag `status/active` → `status/archived`.
    - `/Users/stanislav/AI_NOTES/4_Spaces/Projects/NRA/NRA_Documentation_Summary.md` — sync final commit/status.
    - `/Users/stanislav/AI_NOTES/1_Atlas/_MOC_Projects.md` — update NRA status remark.
    - Optionally update the NRA portfolio snippet in `/Users/stanislav/AI_NOTES/4_Spaces/Reports/Resume_Portfolio_Career_Handoff_2026-11-12.md` (only if owner confirms).
    - Run mandatory Obsidian gate: `python3 /Users/stanislav/AI_NOTES/3_Sources/Scripts/vault_hygiene_check.py` (must PASS 7/7, exit 0).

---

## 5. Hard Safety Rules (Non-Negotiable)

- **NEVER** push local tags `v2.0.0..v2.6.0` or create `v2.7.0` tag (avoid triggering legacy `publish.yml` or publishing to PyPI).
- **NEVER** print, log, commit, or request HF/PyPI secret values in chat.
- **NEVER** copy historical hype numbers ("0 bytes", "150ms", "1265x", "34,600 FPS") into the new README as product claims.
- **NEVER** rewrite historical docs (`docs/NRA_BENCHMARK_REPORTS_COMBINED.md`, `docs/ПЛАН_v2x.md`, `docs/NRA_AUDIT_PLAN_2026-09-30.md`, historical Obsidian notes) — they are the audit trail.
- **NEVER** start Stage 2 (ITMO experiments), v3 format changes, or `ColdText` (`Project_Supercompression_NRA`) during Stage 1 closeout.
- **NEVER** run `--all-features` on `cargo clippy` / `cargo test` (`ebpf` does not compile; `cuda`/`gds` are stubs).
