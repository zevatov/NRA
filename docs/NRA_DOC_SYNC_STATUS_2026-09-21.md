# NRA Documentation Synchronization Status — 2026-09-21

## Update 2026-09-24

- Obsidian project notes (4_Spaces/Projects/NRA/): **synced this turn** — user explicitly authorized vault writes for 2026-09-24 only. [`Project_NRA.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-24.md) rewritten as the current index (product name Neural Ready Archive, source 2.7.0 unpublished, no FPS/GPU-as-product); remaining notes in that folder carry HISTORICAL banners pointing to the repo canon.
- Added [`NRA_HANDOFF_NEXT_2026-09-24.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-24.md); [`NRA_HANDOFF_NEXT_2026-09-21.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-21.md) now points to it as superseded.
- [`NRA_DEVELOPER_SYSTEM_PROMPT.md`](nra/docs/NRA_DEVELOPER_SYSTEM_PROMPT.md): next work = gated 2.7.0 OR Phase 2 slice B; [`NRA_ADR_PHASE2_2026-09-24.md`](nra/docs/NRA_ADR_PHASE2_2026-09-24.md) added to required reading; harvest pytest + harness run added to required checks.
- [`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md): Phase 2 slice A marked DONE; exit gate explicitly NOT closed.
- No push / tag / PyPI / GitHub Release / HF sync / `NRA_PUBLISH` / token revoke / history purge performed.

## Status (2026-09-21 entry, historical)

- Local repository documentation: актуализирована.
- Obsidian project notes and Toolbox cards: **не актуализированы** (на 2026-09-21).
- Причина: Obsidian MCP read works intermittently, but every write operation is rejected by the unavailable `codex-auto-review` service (`model not found` / `fetch failed`).
- No Obsidian note was overwritten or partially modified by that task.
- Vault hygiene check was not run because no vault write completed.

## Updates 2026-09-21 (source 2.7.0 pass)

- Added ADRs to the canon set: [`NRA_ADR_PHASE0_2026-09-21.md`](nra/docs/NRA_ADR_PHASE0_2026-09-21.md), [`NRA_ADR_PHASE1_2026-09-21.md`](nra/docs/NRA_ADR_PHASE1_2026-09-21.md).
- [`NRA_HANDOFF_NEXT_2026-09-21.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-21.md) and [`NRA_DEVELOPER_SYSTEM_PROMPT.md`](nra/docs/NRA_DEVELOPER_SYSTEM_PROMPT.md) rewritten for the actual state: Phase 0 code + Phase 1 local hygiene done; source 2.7.0 unpublished; tag `v2.6.0` frozen; PyPI 1.0.2; required checks exclude `nra-python` and drop `--all-features`.
- [`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md) checkboxes updated honestly (Phase 1 retitled "Canonical unpublished 2.7.0"); [`NRA_HANDOFF_FUTURE_2026-09-21.md`](nra/docs/NRA_HANDOFF_FUTURE_2026-09-21.md) start condition tightened.
- Obsidian vault: still NOT synced (no vault write performed).

## Local canonical documents

- `docs/NRA_ROADMAP_2026-09-21.md`
- `docs/NRA_HANDOFF_NEXT_2026-09-21.md`
- `docs/NRA_HANDOFF_FUTURE_2026-09-21.md`
- `docs/NRA_DEVELOPER_SYSTEM_PROMPT.md`
- `docs/NRA_ADR_PHASE0_2026-09-21.md`
- `docs/NRA_ADR_PHASE1_2026-09-21.md`
- `docs/NRA_TOOLBOX_DECISIONS_2026-09-21.md`
- `README.md`
- `README_RU.md`
- `nra-python/README.md`
- `CHANGELOG.md`

Until Obsidian write access is restored, these repository files are the canonical current documentation for NRA.

---

## Delta 2026-10-05 (doc↔code cross-check, read-only)

- Baseline re-checked against the working tree: HEAD `63cb53a`, source 2.7.0 unpublished, PyPI 1.0.2, dirty tree **112** entries (`git status --porcelain`; was 111).
- Handoff `docs/NRA_HANDOFF_NEXT_2026-09-24.md` is still open; exactly one choice pending: (1) gated push/tag/PyPI/HF 2.7.0 — requires an explicit owner "yes"; (2) Phase 2 slice B not started; (3) v3 not started. Owner-gated items open: P0-02/P0-04, P0-03, QA-B2 TOCTOU/`--force` policy, Windows target. Final QA verdict: CONDITIONAL PASS (2026-10-01).
- Roadmap `docs/NRA_ROADMAP_2026-09-21.md`: Phase 0 revoke+purge and fuzz CI open; Phase 1 sync open (gated); Phase 2 slice A done, slice B and exit gate open; Phase 3 only after Phase 2.
- Doc/code drift confirmed in the tree: QA-B3 — `shm_cache` is now unix-gated in `nra-core/src/lib.rs` (module under `#[cfg(target_family = "unix")]` with a `not(unix)` stub; `shm_cache.rs` itself still `not(wasm)`), Windows runtime unverified, 2026-10-01 evidence still OPEN; README quickstart uses `filter_ext`, which does not exist in nra-python; README says "B+ Tree" while the audit found HashMap; `specs/specification_v1.md` describes a 64-byte header vs `format.rs` `HEADER_SIZE = 32` (already recorded in the project card — not new).
- Proposed next step (not executed): no push/tag 2.7.0 and no v3. First, a targeted docs sync with code: update QA-B3 status ("cfg in tree, Windows runtime unverified"), README quickstart without `filter_ext`, drop or qualify "B+ Tree". Phase 2 slice B stays unstarted until the owner explicitly selects it over this sync. *(superseded 2026-10-05: executed the same day — see below.)*

## Delta 2026-10-05 (doc-closeout executed, techwriter, docs only)

The proposed doc-sync was **executed on 2026-10-05**. Code, git, push/tag/PyPI/HF untouched; history of this file preserved.

- [`docs/NRA_HANDOFF_NEXT_2026-09-24.md`](NRA_HANDOFF_NEXT_2026-09-24.md) — "CLOSED as tracker 2026-10-05" block prepended: the 2026-09-24 "choose ONE" fork is closed as a documentation action; no engineering option chosen. Not started/closed: (1) gated push/tag/PyPI/HF 2.7.0, (2) Phase 2 slice B, (3) v3 forbidden. Owner-gated items stay open: P0-02/P0-04, P0-03, QA-B2 TOCTOU/`--force`, Windows runtime.
- [`docs/NRA_FINAL_QA_EVIDENCE_2026-10-01.md`](NRA_FINAL_QA_EVIDENCE_2026-10-01.md) — delta note prepended, verdict and evidence body untouched: QA-B3 "code fix не внесён" part superseded 2026-10-05 (`shm_cache` cfg is unix in [`nra-core/src/lib.rs`](../nra-core/src/lib.rs:22)); Windows runtime still unverified → QA-B3/P0-08 remain OPEN, owner-only.
- [`README.md`](../README.md) + [`README_RU.md`](../README_RU.md) — false quickstart fixed (verified against [`nra-python/nra_datasets/pytorch.py`](../nra-python/nra_datasets/pytorch.py): `NRAMapDataset` takes a local path only, no `filter_ext`; URL path = `NRACloudDataset`) and "B+ Tree" wording replaced with in-memory manifest hash lookup (audit: HashMap/binary search, not a B+ Tree). Drafts `README 2.md` / `README_v2_draft.md` kept.
- [`docs/specs/specification_v1.md`](specs/specification_v1.md) — single header note: implementation v3 uses a 32-byte header ([`format.rs`](../nra-core/src/format.rs:3) `HEADER_SIZE = 32`); the 64-byte v1.0 layout is not the contract of the current code. Document not rewritten.
- [`docs/NRA_ROADMAP_2026-09-21.md`](NRA_ROADMAP_2026-09-21.md) — one tracker-status line only; engineering items unchanged (slice B, Phase 0 revoke+purge, Phase 1 physical sync remain open).
- Obsidian `Project_NRA.md` — status updated (tracker CLOSED 2026-10-05; remainder = owner-gated list + unstarted Phase 2 slice B; `modified: 2026-10-05`).

**Not closed by this closeout (unchanged):** gated 2.7.0 release, Phase 2 slice B, P0-02/P0-04, P0-03, QA-B2 TOCTOU/`--force` policy, Windows runtime verification; v3 stays forbidden.

---

## Delta 2026-10-05 (post-fetch repo state + README historical banners, techwriter, docs only)

Facts from the `git fetch` reconciliation of 2026-10-05 (read-only; fetch performed, no files changed by it; benchmark numbers not re-validated and not recalculated):

- Local `main` HEAD `63cb53a` = tag `v2.6.0`. `origin/main` = `f4479a96` (Merge PR #1); `origin/dev` = `65e69a47`.
- Ahead/behind local main vs origin/main = **45/1**; merge-base = `65e69a47`.
- GitHub `main` is neither a descendant nor an ancestor of `v2.6.0` (different trees): 45 local commits (v2.0.0…v2.6.0) are absent from GitHub. Public tags remain only `v1.0.2` and `v1.0.3`; PyPI still **1.0.2** only.
- Dirty tree **113** entries (89 M + 24 ??). Duplicate READMEs and tracked `docs/assets_old/` (51 files) plus 8 ` 2.` copies in `docs/assets/` remain in the index — not deleted in this pass.
- Not marked as done: merge, push, filter-repo, Phase 2 slice B, release. These remain not started (gated / owner-only).

README banners added in this pass (annotation lines only; tables and images kept; drafts `README 2.md`, `README_RU 2.md`, `README_v2_draft.md` not deleted):

- [`README.md`](../README.md) — historical annotation above the comparison table containing "Time to first batch (5 GB)" and above "## ⚡ Packing Benchmark (CIFAR-10, 60K files, macOS)": numbers are historical, not a 2.7.0 contract, not re-verified on 2026-10-05.
- [`README_RU.md`](../README_RU.md) — same annotation above "## ⚡ Почему старые форматы мертвы? (Наши Бенчмарки)" and above "## 🏆 Конкурентный Радар: NRA против Всех" ("NRA v2.5.2 — единственный…"); plus `*(historical)*` appended to the EN whitepaper line in the docs list (the RU whitepaper line already had an equivalent note).
- Already-historical cloud blocks in both READMEs were not double-annotated.

Obsidian [`Project_NRA.md`](../../../4_Spaces/Projects/NRA/Project_NRA.md) — the stale "origin/main stale / fetch not performed" row in the "Публичные версии vs локальные" table replaced with the same fetch facts (fetch done, HEADs, 45/1, merge-base, tags/PyPI, dirty 113, duplicates in index, nothing merged/pushed).

---

## Delta 2026-10-05 (release-gate handoff + session prompt, techwriter, docs only)

- Added [`NRA_HANDOFF_NEXT_2026-10-05.md`](NRA_HANDOFF_NEXT_2026-10-05.md) — session-канон с 2026-10-05: честный статус (doc-closeout сделан, инженерия НЕ завершена), факты веток/тегов, пайплайн L1/L2/L3 как release gate (запуск заблокирован, пока владелец не освободит ноутбук), запрет публикации без L1+L2 и GPU/конкурентных цифр без L3.
- Added [`NRA_SESSION_PROMPT_2026-10-05.md`](NRA_SESSION_PROMPT_2026-10-05.md) — текст для копирования в новый чат: сначала handoff + [`SECURITY.md`](../SECURITY.md); правила — не тестировать без разрешения владельца, не пушить/не тегировать до L1+L2, historical-цифры не выдавать за новые, HF-токен только из Keychain (`nra-huggingface` / `$USER`).
- [`NRA_HANDOFF_NEXT_2026-09-24.md`](NRA_HANDOFF_NEXT_2026-09-24.md) — одна строка в начале: superseded as canon 2026-10-05, остаётся историей трекера.
- [`NRA_ROADMAP_2026-09-21.md`](NRA_ROADMAP_2026-09-21.md) — одна строка: release-gate тестов добавлен, не начат.
- [`nra/SECURITY.md`](../SECURITY.md) — секция HF переписана на точные шаги создания fine-grained токена без секрета (Keychain-only, без значений).
- Obsidian [`Project_NRA.md`](../../../4_Spaces/Projects/NRA/Project_NRA.md) — компактный блок «Пайплайн тестов — release gate, не начат, 2026-10-05» + ссылки на новые файлы; `modified: 2026-10-05`.
- Tests/benchmarks NOT run this pass (blocked by design); no secrets written to any file; git untouched.

## Delta 2026-10-06 (canon rollover + Keychain import, techwriter, docs only)

- Added [`NRA_HANDOFF_NEXT_2026-10-06.md`](NRA_HANDOFF_NEXT_2026-10-06.md) (new canon) and [`NRA_SESSION_PROMPT_2026-10-06.md`](NRA_SESSION_PROMPT_2026-10-06.md); both 2026-10-05 files prepended with a single superseded/устарел line and kept as history.
- [`nra/SECURITY.md`](../SECURITY.md) — one delta line in the HF section: token imported to macOS Keychain (`nra-huggingface` / `HF_TOKEN` / `$USER`), record length **120** vs typical ~37 (not a validity check; API not called), `hf.env` deleted; revoke/re-issue owner-only, `filter-repo` not to be done. Token-creation commands untouched.
- Obsidian [`Project_NRA.md`](../../../4_Spaces/Projects/NRA/Project_NRA.md) — compact «2026-10-06» block prepended + links to the new files; `modified: 2026-10-06`. Contradiction resolved: next step is **writing the L1 protocol and stopping**, the run itself only after explicit "ноутбук свободен" + separate owner-«да».
- Engineering NOT done: L1/L2/L3 protocol+runs, commit of dirty 113, merge/push, v2 branch, Phase 2 slice B, release. Topology unchanged (`63cb53a` = v2.6.0; `origin/main` `f4479a96`, 45/1, merge-base `65e69a47`; PyPI 1.0.2; GitHub tags v1.0.2/v1.0.3).
- Tests/benchmarks NOT run this pass; no secret values written to any file; git untouched.

## Delta 2026-10-06 (local history rewrite pointer, techwriter, docs only)

- Local history rewritten with `git-filter-repo` (HF literal → `REDACTED_HF_TOKEN`, 0 pattern matches everywhere): new HEAD/`main` `a2a98a2` = tag `v2.6.0` (`d5e65fe`); old `63cb53a` unreachable and no longer valid as HEAD; GitHub untouched (`origin/main` `f4479a96`, `origin/dev` `65e69a47`, public tags v1.0.2/v1.0.3, PyPI 1.0.2); dirty **117** stays uncommitted; on-site revoke still owner-only; do not run `filter-repo` again — updated in [`NRA_HANDOFF_NEXT_2026-10-06.md`](NRA_HANDOFF_NEXT_2026-10-06.md), [`NRA_SESSION_PROMPT_2026-10-06.md`](NRA_SESSION_PROMPT_2026-10-06.md), [`../SECURITY.md`](../SECURITY.md) and Obsidian `Project_NRA.md`.

---

## Delta 2026-12-04 (strategic pivot: format EOL / R&D closeout + future ITMO academic track, docs only)

- **Owner decision (2026-12-04):** Active product development and support of the `.nra` format officially ended (EOL / Maintenance Frozen → Research Prototype & Engineering Postmortem). Rationale: rapid 2025–2026 AI data-format evolution (Lance v2 / Blob v2 on HF Hub, HF Xet + Parquet CDC, Lightning LitData + Fernet, WebDataset/wids, MosaicML Streaming, Vortex/Icechunk), verified solid-archive over-fetch / cache-thrashing / RTX 5090 trade-offs, and 0 external adoption at the `2026-12-15` kill-criteria window. Chosen trajectory: **Stage 1 (NOW, next chat)** — closeout, local cleanup, honest EN/RU Postmortem README & GitHub repositioning (`zevatov/NRA`); **Stage 2 (FUTURE, deferred)** — ITMO academic research track (НИР / курсовая / ВКР) reusing `bench/harvest` and empirical findings.
- **Created new canonical documents:**
  - [`NRA_ROADMAP_2026-12-04.md`](NRA_ROADMAP_2026-12-04.md) (Stage 1 Closeout & GitHub Repositioning → Stage 2 ITMO Academic Track).
  - [`NRA_HANDOFF_NEXT_2026-12-04.md`](NRA_HANDOFF_NEXT_2026-12-04.md) (full baseline, verified postmortem facts, Phase A–D execution plan, safety gates).
  - [`NRA_SESSION_PROMPT_2026-12-04.md`](NRA_SESSION_PROMPT_2026-12-04.md) (copy-paste prompt for the execution chat).
- **Superseded banners prepended (history preserved):** [`NRA_ROADMAP_2026-09-21.md`](NRA_ROADMAP_2026-09-21.md), [`NRA_HANDOFF_NEXT_2026-10-06.md`](NRA_HANDOFF_NEXT_2026-10-06.md), [`NRA_SESSION_PROMPT_2026-10-06.md`](NRA_SESSION_PROMPT_2026-10-06.md), [`NRA_HANDOFF_FUTURE_2026-09-21.md`](NRA_HANDOFF_FUTURE_2026-09-21.md), [`NRA_DEVELOPER_SYSTEM_PROMPT.md`](NRA_DEVELOPER_SYSTEM_PROMPT.md).
- **Obsidian synced:** `4_Spaces/Projects/NRA/Project_NRA.md`, `4_Spaces/Projects/NRA/NRA_Documentation_Summary.md`, and `1_Atlas/_MOC_Projects.md` updated to the 2026-12-04 canon and verified with `vault_hygiene_check.py`.
- **Not executed in this pass (deferred to next chat):** code changes, `README.md`/`README_RU.md`/`SECURITY.md`/`CHANGELOG.md` rewrites, git commits, `filter-repo`, GitHub push/edit/archive, PyPI/HF actions, local disk cleanup. Dirty tree: **120** entries on HEAD `a2a98a2`.

## Delta 2026-12-04 (Stage 1 execution — repo cleanup & EOL Postmortem docs)

- Created full pre-closeout safety backup outside the repository (`../nra-pre-closeout-backup-2026-12-04.bundle`).
- Removed tracked repository bloat and duplicate drafts from the working tree: `.fonts/`, `.fonts_clean/`, `docs/assets_old/`, `README 2.md`, `README_RU 2.md`, `README_v2_draft.md`, `test_charts.py`, and `test_theme*`; updated `.gitignore` (`.fonts*/`, `test_theme*`, `*.cast`, `.pytest_cache/`, `dist/`).
- Rewrote [`../README.md`](../README.md) and [`../README_RU.md`](../README_RU.md) with full EN/RU parity as an **Archived R&D Prototype & Systems Engineering Postmortem** (EOL Dec 2026 announcement, verified archive footprint / HF HTTP Range byte-amplification / RTX 5090 tables, code-level architectural root causes, 2026+ production alternatives, legacy PyPI `1.0.2` warning, and deferred ITMO Stage 2 research scope).
- Updated [`../SECURITY.md`](../SECURITY.md) (End-of-Life policy, `2.7.0` hardening summary vs unsupported PyPI `1.0.2`, known architectural security limitations, no internal scratchpad paths/notes), [`../CHANGELOG.md`](../CHANGELOG.md) (`2.7.0` Final Research Snapshot — EOL), the top status banner in [`../nra-python/README.md`](../nra-python/README.md), and the three archived Hugging Face dataset card templates ([`HF_README_NRA_BENCHMARKS.md`](HF_README_NRA_BENCHMARKS.md), [`HF_README_CIFAR10.md`](HF_README_CIFAR10.md), [`HF_README_FOOD101.md`](HF_README_FOOD101.md)) aligned to actual hosted HF files.
