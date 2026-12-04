# NRA Roadmap — 2026-12-04 (Closeout & Repositioning → ITMO Academic Track)

> **Supersedes:** [`NRA_ROADMAP_2026-09-21.md`](NRA_ROADMAP_2026-09-21.md) (product track Phase 0–3 closed/cancelled as product development on 2026-12-04).
> **Companion Canon:** [`NRA_HANDOFF_NEXT_2026-12-04.md`](NRA_HANDOFF_NEXT_2026-12-04.md) · [`NRA_SESSION_PROMPT_2026-12-04.md`](NRA_SESSION_PROMPT_2026-12-04.md) · [`SECURITY.md`](../SECURITY.md)

---

## 1. Strategic Decision (2026-12-04)

**Active product development and maintenance of the `.nra` archive format is officially ended (EOL / Maintenance Frozen → Research Prototype & Engineering Postmortem).**

We follow a two-stage trajectory:

1. **Stage 1 (NOW — execute in next chat):** Honest closeout, security hygiene, local cleanup, and **updating GitHub `zevatov/NRA` to reflect the pivot** — turning the repository from a stale May 2026 hype landing page into a transparent **R&D Case Study & Systems Postmortem** announcing end of format support and explaining what was learned.
2. **Stage 2 (FUTURE — deferred, triggered for university coursework/thesis):** Repurpose the codebase, empirical findings, and `bench/harvest` harness into an **ITMO academic research work (НИР / курсовая / ВКР)** investigating solid-archive trade-offs for cloud random-access ML training.

### Why format support is ending (honest rationale)

The AI data infrastructure space moves extremely fast. An architecture that might have stood out a year earlier has now been overtaken on every axis by mature, heavily-funded standards:

| Original NRA Promise | Industry Standard in Late 2026 |
|---|---|
| CDC deduplication for ML datasets & weights | **Hugging Face Xet + Parquet CDC** (GearHash + LZ4F Xorbs, native `use_content_defined_chunking=True` in PyArrow/Hub) |
| Heterogeneous multimodal random access from cloud | **Lance v2 (Blob v2)** — Rust/Arrow core, natively supported on HF Hub (`hf://`), lazy seekable media handles, global shuffle over S3/HF, ACID versioning, DuckDB/Ray/PyTorch/LeRobot |
| Encrypted PyTorch DDP cloud streaming | **Lightning LitData + `FernetEncryption`** (native S3/GCS/Azure/R2, sample/chunk encryption, exact mid-epoch resume) |
| Standard sequential cloud streaming & indexed tar | **WebDataset + `wids`**, **MosaicML Streaming (`.mds`)**, **ArrayRecord + Grain** |
| Next-gen columnar / GPU / tensor formats | **Vortex** (LF AI & Data, GPU-native decompression), **Meta Nimble**, **Icechunk + Zarr v3**, **Seekable Zstd** |

At the same time, real-world testing and the September–October 2026 audit (`NRA_AUDIT_PLAN_2026-09-30.md`, 177 findings) established clear engineering constraints:

- **Cloud traffic over-fetch & cache thrashing:** CIFAR-10 global shuffle fetched **623.5 MB** vs WebDataset **106.3 MB** (~5.9×); Imagenette (530 MB) hit LRU/FIFO cache thrashing (**~6.5 GB** downloaded, 40 min, aborted); even after v2.6.0/v2.6.2 fixes, cold-epoch traffic remained 1.46×–2.03× on Imagenette and **7.5×** on Speech Commands (335.8 MB for a 44.5 MB archive).
- **Cold manifest latency:** 30–150 s (up to 357 s on Imagenette) vs 2–3 s for WebDataset.
- **Local NVIDIA RTX 5090 (Clore.ai) loss:** NRA trailed WebDataset, Arrow, TFRecord, and Raw Files on both Wikiart (135.4 vs 285.6 FPS) and Mixed datasets (386.4 vs 436–481 FPS).
- **Root causes still architectural in 2.7.0:** file-level sharding (`sampler.rs:167,189` distributes the same solid blocks to every worker), whole-epoch prefetch (`nra-python/src/lib.rs:611`) over a 64-block FIFO cache (`async_reader.rs:41,284-290`), unencrypted/unauthenticated manifest, and solid-block granularity (256 KiB – 8 MiB).
- **Zero external adoption:** 1 GitHub star (owner), 0 forks, 0 issues, 0 PRs, 1 unique GitHub view in 14 days, ~18/mo automated PyPI downloads on legacy `1.0.2`. Kill-criteria deadline (`2026-12-15` in `NRA_AUDIT_PLAN_2026-09-30.md`) reached with 0/4 criteria met.

Continuing product development into v3 would be sunk-cost chasing. Closing the format cleanly turns the work already done (Rust/PyO3 core, 177-finding audit, Phase 0 security fixes, empirical postmortem) into a high-trust engineering & research artifact.

---

## 2. Stage 1 — Conservation, GitHub Repositioning & Closeout (NOW)

> **Target execution:** Next chat session (~1–2 days total effort).
> **Rule:** Every step tagged **[GATED]** requires an explicit owner `"yes"` immediately before execution. Never push `v2.0.0..v2.6.0` tags and never trigger legacy `publish.yml`.

### Step 1.0 — Security & Backup Pre-Flight **[GATED / OWNER-ONLY]**
- [ ] **Owner-only:** Confirm old leaked Hugging Face token has been revoked at `https://huggingface.co/settings/tokens`.
- [ ] **Owner-only:** Inspect or delete/re-issue macOS Keychain entry `nra-huggingface` (recorded length was 120 chars vs typical ~37; do not print secret in chat).
- [ ] Confirm `vars.NRA_PUBLISH` is NOT set on GitHub and no `v*` tag push will occur.
- [ ] Create full local safety backup outside repo: `git bundle create /Users/stanislav/Проекты/NRA/nra-pre-closeout-backup-2026-12-04.bundle --all`.

### Step 1.1 — Local Repo Hygiene & Final Commit Package
- [ ] Remove tracked repository bloat and junk duplicates from the working tree before final commits:
  - `.fonts/` (~186 MB) and `.fonts_clean/` (~7.5 MB)
  - `docs/assets_old/` (~31 MB duplicate assets)
  - `README 2.md`, `README_RU 2.md`, `README_v2_draft.md`, `test_theme.*`, `test_charts.py`
  - Add `.fonts*/`, `test_theme.*`, `*.cast` to `.gitignore`.
  - **[GATED decision]** Decide whether to strip `.fonts*` from local git history via one deliberate `git-filter-repo` pass (so pushed `.git` pack is lean, < 50 MB instead of 139 MB) OR keep history as-is and drop them in the closeout commit.
- [ ] Verify local green gates (no `--all-features`):
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`
  - `cargo test --workspace --exclude nra-python --all-targets`
  - `python3 -m pytest -q bench/harvest/tests` (and `nra-python/tests` if venv wheel is intact)
  - `git diff --check`
- [ ] Update closeout metadata files:
  - `SECURITY.md`: mark project **Archived / End-of-Life (no active security support)**; note that `2.7.0` source snapshot includes Phase 0 security fixes while PyPI `1.0.2` is legacy and unmaintained; remove internal owner scratchpad notes from public `SECURITY.md`.
  - `CHANGELOG.md`: add final `2.7.0 (Final Research Snapshot — EOL)` entry summarizing Phase 0/1 security hardening, audit fixes (QA-B1/B2/B4, DDP P1-16), `bench/harvest` slice A, and end of format support.
- [ ] Commit all dirty changes in clean, logical commits (no secrets, no `.fonts*`, no `v*` tags).

### Step 1.2 — Rewrite Public `README.md` & `README_RU.md` (Pivot & Postmortem)
- [ ] Rewrite both [`README.md`](../README.md) and [`README_RU.md`](../README_RU.md) with full EN/RU parity:
  1. **Top Status Banner:** Explicitly announce **End of Active Support / Archived Research Prototype (December 2026)** and state plainly that the `.nra` format is deprecated because the AI ecosystem evolved rapidly (Lance v2, HF Xet, LitData, WebDataset/wids).
  2. **Remove all legacy hype & broken promises:** delete *"0 bytes"*, *"0.6 sec"*, *"150ms"*, *"Why Legacy Formats Are Dead"*, unverified FPS tables, broken `food-101.nra` URLs, and non-existent `cargo install nra-cli`.
  3. **What Was Built:** factual overview of the Rust/PyO3 architecture (FastCDC, Zstd/LZ4 solid blocks, AES-256-GCM with AAD, HTTP Range reader, deterministic sampler, Phase 0/1 security audit across 177 findings with verified regression tests).
  4. **Systems Postmortem (Key Empirical Findings):** honest table & explanation of why solid archives hit over-fetch under global shuffle (CIFAR-10 623.5 vs 106.3 MB, Speech Commands 7.5×, Imagenette 6.5 GB cache thrashing), manifest startup latency (30–357 s), RTX 5090 NVMe results vs WebDataset/Arrow/TFRecord, and the architectural root causes (file-level sharding, whole-epoch prefetch over FIFO cache, solid-block granularity).
  5. **Recommended Production Alternatives (2026+):** Lance v2 / Blob v2, Hugging Face Xet + Parquet CDC, Lightning LitData (+ Fernet), WebDataset + wids, MosaicML Streaming, Vortex / Icechunk.
  6. **Future Academic Scope:** brief note that the repository and `bench/harvest` harness remain preserved as the baseline for an empirical systems study (ITMO coursework/research).
  7. **PyPI Notice:** explicitly warn that `pip install nra` (`1.0.2`) is an archived legacy release from April 2026 and is not maintained.

### Step 1.3 — Update & Reposition GitHub (`zevatov/NRA`) **[GATED]**
- [ ] **Branch reconciliation (requires explicit owner choice):**
  - Recommended clean path: preserve current GitHub `origin/main` (`f4479a9`) as an archive branch `archive/v1-legacy` on GitHub, then push the cleaned `2.7.0` closeout history (including the new gated `.github/workflows/ci.yml` and `publish.yml`) to `main`.
  - Delete stale remote `dev` branch (optional, owner choice).
  - **NEVER** push local tags `v2.0.0..v2.6.0`. Do not publish to PyPI or crates.io.
- [ ] Wait for GitHub Actions `CI` workflow on the new `main` to pass green.
- [ ] Update GitHub repository metadata via `gh repo edit zevatov/NRA`:
  - Description: `Archived R&D prototype & systems postmortem: Rust/PyO3 ML archive format (FastCDC, Zstd, AES-GCM, HTTP Range). Support ended Dec 2026 — superseded by Lance v2, HF Xet & LitData.`
  - Topics: keep technical tags (`rust`, `python`, `pytorch`, `compression`, `deduplication`, `datasets`) and add `research-prototype`, `postmortem`.
- [ ] **Owner choice on external artifacts:**
  - GitHub Archive state: either **archive `zevatov/NRA` now** (`gh repo archive`, can be unarchived later for ITMO Stage 2) OR keep unarchived in read-only maintenance-frozen state until Stage 2.
  - Private `zevatov/nra-manager-pro` (`nra-gui`): archive on GitHub.
  - PyPI `nra==1.0.2`: leave as legacy with README warning, or yank manually.
  - Hugging Face `zevatov/nra-*` cards: optionally add "Archived R&D artifact" banner if HF token is refreshed; otherwise leave untouched.

### Step 1.4 — Local Disk Cleanup & Obsidian Closeout Sync
- [ ] After verifying backup bundle + green GitHub push, reclaim **~9.1+ GB** locally **[GATED]**:
  - `nra/target/` (~6.8 GB)
  - `nra/nra-python/.venv/` (~2.3 GB)
  - `../.audit-sandbox/` and `../.agit-tmp/` (Oct 1 audit scratch directories)
- [ ] Update Obsidian:
  - `4_Spaces/Projects/NRA/Project_NRA.md` (mark Stage 1 DONE, update commit hash, change tag to `status/archived` once closed).
  - `1_Atlas/_MOC_Projects.md` (update status note).
  - Optionally align the NRA bullet in `4_Spaces/Reports/Resume_Portfolio_Career_Handoff_2026-11-12.md` so resume links match the honest R&D Case Study framing.
  - Run `python3 /Users/stanislav/AI_NOTES/3_Sources/Scripts/vault_hygiene_check.py` (7/7 PASS).

### Stage 1 Exit Gate (Definition of Done)
1. Public GitHub `zevatov/NRA` shows the honest EN+RU Postmortem/EOL README, clean commit history, updated description, and green CI.
2. Zero leaked secrets, zero `.fonts*` bloat in the live tree, no broken quickstart claims, no accidental PyPI/tag release.
3. Local backup bundle exists, ~9 GB temporary build/venv/sandbox artifacts reclaimed.
4. Obsidian `Project_NRA.md` and `NRA_DOC_SYNC_STATUS_2026-09-21.md` updated and verified (`vault_hygiene_check.py` exit 0).

---

## 3. Stage 2 — Future Academic Research Track (ITMO: НИР / Курсовая / ВКР)

> **Status:** Deferred (do NOT start during Stage 1). Triggered later when needed for ITMO coursework, research seminar (НИР), or thesis (ВКР, ФТИИ, 02.03.03).

### Working Research Theme
**RU:** *«Анализ архитектурных компромиссов solid-архивов при облачном случайном доступе в задачах обучения ML-моделей: эффекты over-fetch и cache thrashing в сравнении с Lance v2, WebDataset и Hugging Face Xet»*  
**EN:** *“Empirical Trade-offs of Solid-Block Archives for Cloud Random-Access ML Training: Over-Fetch, Cache Thrashing, and Comparative Evaluation Against Lance v2, WebDataset, and HF Xet”*

### Research Questions (already grounded in NRA data)
1. **Block amplification vs compression ratio:** How does solid-block size (`256 KiB`–`8 MiB`) trade off CDC/Zstd storage savings against HTTP Range byte amplification (`bytes_fetched / useful_bytes`) under sequential vs block-window vs global-shuffle access?
2. **Sharding & prefetch pathology:** Quantitatively, how much excess cloud egress comes from (a) file-level vs block-level worker sharding (`sampler.rs`) and (b) unbounded epoch prefetch over a fixed FIFO block cache (`async_reader.rs`)?
3. **Cold-start & metadata layout:** What is the TTFB penalty of a monolithic compressed front-manifest (`NRA`) vs sharded tar indices (`wids`), columnar metadata (`Lance v2`), and chunk-addressed storage (`HF Xet`)?
4. **End-to-end training & economics:** Using the analytical model from [`NRA_HANDOFF_FUTURE_2026-09-21.md`](NRA_HANDOFF_FUTURE_2026-09-21.md) — `T = T_manifest + N_requests * RTT + bytes_fetched / bandwidth + decode` — when (if ever) can an encrypted single-file solid archive beat Lance v2 + SSE-KMS or LitData + Fernet on total cloud cost?

### Planned Academic Deliverables (when triggered)
- [ ] **2.1 Protocol & Reproducible Harness:** Extend existing [`bench/harvest/`](../bench/harvest) (`schema_version = 1`) on a clean dedicated research branch (`research/itmo-study`, `comparable: true`) with an identical heterogeneous multimodal corpus (images + text + audio, ≥ 1–5 GB) and real adapters for NRA, WebDataset/wids, Lance v2, and LitData.
- [ ] **2.2 Controlled Ablation Experiment:** Isolate and measure (1) current file-level sharding vs block-level sharding and (2) unbounded prefetch vs bounded sliding-window LRU — as a purely empirical academic comparison (not a product relaunch).
- [ ] **2.3 Reproducible Artifact Bundle:** Raw `runs.jsonl`, `samples.jsonl`, hardware specs, exact commands, and statistical analysis scripts (median, p95, p99, IQR/MAD, byte amplification, USD egress estimate).
- [ ] **2.4 Academic Paper / Report & Defense Slides:** IMRAD structure (Introduction, Related Work 2025–2026, Architecture & Threat Model, Experimental Setup, Empirical Results & Negative Findings, Discussion & Recommendations).

---

## 4. Explicit Non-Goals (Permanent)

- **NO product relaunch** of `.nra` as a general-purpose AI format.
- **NO v3 production format** (block-group layout, custom binary migrations, `nra://` protocol, Registry server).
- **NO scope creep / buzzword subsystems:** GUI (`nra-manager-pro`), FUSE, MCP/RAG server, GPU CUDA/GDS/nvcomp, eBPF prefetcher, Poincaré self-healing, Hilbert lensing.
- **NO mixing `ColdText` (`Project_Supercompression_NRA`) into NRA:** the Russian cold-text compression spec remains a completely separate, unmeasured Python hypothesis outside NRA.
- **NO unverified FPS marketing** anywhere in public or academic texts.
