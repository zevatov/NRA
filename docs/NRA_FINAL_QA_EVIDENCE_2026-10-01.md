# NRA Final Quality Gate: независимая приёмка после QA-B4, 2026-10-01

> **Delta 2026-10-05 (doc-only, вердикт этого evidence не меняет):** по QA-B3 — cfg-гейт `shm_cache` уже unix в рабочем дереве ([`lib.rs`](../nra-core/src/lib.rs:22): модуль под `#[cfg(target_family = "unix")]` + `not(unix)`-stub; сам [`shm_cache.rs`](../nra-core/src/shm_cache.rs) остаётся `not(wasm)`). Формулировка «OPEN (code fix не внесён)» в строке QA-B3 таблицы §2 — **superseded 2026-10-05** в части «code fix не внесён». Реальный Windows runtime по-прежнему **не проверялся** (Windows target не установлен) — QA-B3/P0-08 остаются OPEN, owner-only. Зафиксировано в [`NRA_DOC_SYNC_STATUS_2026-09-21.md`](NRA_DOC_SYNC_STATUS_2026-09-21.md) (Delta 2026-10-05); сам этот evidence не переписывался.

- **Роль:** debug (финальный Quality Gate). Всё ниже — собственные свежие прогоны 2026-10-01 19:54–19:58 MSK; отчёты исполнителей ([`NRA_QA_EVIDENCE_2026-10-01.md`](NRA_QA_EVIDENCE_2026-10-01.md), [`NRA_QA_FIX_EVIDENCE_2026-10-01.md`](NRA_QA_FIX_EVIDENCE_2026-10-01.md), [`NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md`](NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md), [`NRA_DDP_FIX_EVIDENCE_2026-10-01.md`](NRA_DDP_FIX_EVIDENCE_2026-10-01.md), [`NRA_DEVOPS_EVIDENCE_2026-10-01.md`](NRA_DEVOPS_EVIDENCE_2026-10-01.md)) использованы только как карта скоупа.
- **Базис:** HEAD `63cb53a` (main, «Release v2.6.0 Trust Sprint»). Рабочее дерево dirty сохранено: `git status --porcelain | wc -l` = **111** (88 modified, 23 untracked) — идентично до и после этого хода; никакой production-код, документация (кроме нового evidence-файла ниже) и история не изменялись. Не выполнялись: reset/stash/clean/revert/commit/push/publish/history-rewrite.
- **Метод:** все shell/тесты — memo_exec; каждый exit code получен свежим прогоном в этом ходе.

## 1. Итоговый вердикт: CONDITIONAL PASS

**Все автоматизируемые на этой машине гейты — зелёные свежими прогонами. Условие:** остаются открытые blocker'ы, не закрываемые без owner-only действий (Windows target, HF-токен, разбивка dirty-дерева) и незакрытые фичи (QA-B3 Windows compile-fix, QA-B2 policy). **Аудит не объявляется завершённым.**

## 2. Матрица ID

| ID | Состояние | Основание (свежее) |
|---|---|---|
| QA-B1 (verify-beta embedding false positive) | **CLOSED (macOS-verified)** | security_cli: `verify_beta_passes_on_valid_embedding_archive` ok; exit 0 |
| QA-B2 (extraction overwrite policy) | **PARTIALLY CLOSED** | fail-closed тесты ok (`unpack_refuses_to_overwrite_existing_file/_leaf_symlink`); TOCTOU-остаток и `--force`/policy — open, owner decision |
| QA-B3 (Windows compile, P0-08) | **OPEN (code fix не внесён)** | `shm_cache` по-прежнему `#[cfg(not(target_family = "wasm"))]` ([`lib.rs`](../nra-core/src/lib.rs:22)) + `libc::shm_open` ([`shm_cache.rs`](../nra-core/src/shm_cache.rs:137)); `gpu_direct.rs` fallback с `posix_memalign` ([`gpu_direct.rs`](../nra-core/src/gpu_direct.rs:66)) гейтится `not(wasm)`, не `not(unix)` |
| P0-08 (Windows verification) | **OPEN, owner-only** | `rustup target list --installed`: только `aarch64-apple-darwin`, `wasm32-wasip1`; Windows-проверка невозможна локально |
| QA-B4 (multi-chunk BLAKE3 в verify-beta) | **CLOSED (macOS-verified)** | см. §3; 5 новых тестов зелёные |
| P0-02/P0-04 (HF-токен в истории) | **OPEN, owner-only** | revoke/rotate + `git filter-repo`; вне машины |
| P0-03 (dirty tree → коммиты + gates на clean checkout) | **OPEN, owner-only** | 111 записей dirty; все фиксы существуют только в рабочем дереве |
| P1-16/F071 (DDP sampler) | **CLOSED** | `cargo test -p nra-core sampler::tests --lib` = 14 passed, exit 0; `pytest nra-python/tests` = 170 passed, exit 0 |

## 3. QA-B4 contract — свежая независимая проверка

Targeted `CARGO_INCREMENTAL=0 cargo test -p nra-cli --test security_cli` → exit 0, **19 passed**, среди них контрактные:

1. `verify_beta_passes_on_valid_multichunk_plain_archive` — ok (300 KiB LCG, десятки чанков, recipe>1 проверен фикстурой).
2. `verify_beta_passes_on_valid_multichunk_embedding_archive` — ok (200k f32 `.emb`, транспонированный multi-chunk поток).
3. `verify_beta_fails_on_corrupted_multichunk_first_middle_last` — ok (флип 8 байт сжатого блока первого/среднего/последнего чанка → 3× отказ).
4. `verify_beta_fails_on_truncated_archive` — ok (усечение хвоста на 1 KiB → отказ, не тихий успех).
5. `verify_beta_fails_on_payload_replaced_with_consistent_crc` — ok (payload подменён, CRC32 пересчитан → отказ именно от BLAKE3-ветки: `content hash mismatch`).

**Статическая проверка кода verify-beta** ([`main.rs`](../nra-cli/src/main.rs:968)–[1105](../nra-cli/src/main.rs:1105)): `unwrap()/expect()/panic!` в `nra-cli/src/main.rs` отсутствуют (grep = 0 совпадений); все отказы канонизации/чтения/сверки агрегируются в `hash_failures` → ненулевой exit (F093). **Bounded memory:** в памяти файл (checked против `MAX_FILE_ORIGINAL`), канонический Cow и один чанк за раз (`read_chunk` ≤ 64 KiB CDC); накопления реконструированного файла нет. Перекрытие/недобор чанков детектируется (`recipe/payload divergence`, checked_add на границе). Ограничение честно: канонизация требует файла целиком (2× размер для embedding) — как до QA-B4, задокументировано в [`NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md`](NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md) §6.

## 4. Свежие прогоны — команды и exit codes

| Проверка | Команда | Exit | Результат |
|---|---|---|---|
| fmt | `cargo fmt --all -- --check` | **0** | — |
| clippy | `CARGO_INCREMENTAL=0 cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | **0** | 0 warnings-as-errors |
| workspace tests | `CARGO_INCREMENTAL=0 cargo test --workspace --exclude nra-python` | **0** | **169 passed, 0 failed** (core 121, security_cli 19, security_p0 12, integrity 4, v2_features 4, e2e_server 2, registry-server 6, tensor 1) |
| targeted verify/security | `CARGO_INCREMENTAL=0 cargo test -p nra-cli --test security_cli` | **0** | 19 passed (полный список в §3) |
| bench_tool | включён в workspace-прогон (все targets) | 0 | 0 тестов в bench_tool (harness-покрытие в Python) |
| harvest | `pytest bench/harvest/tests -q` (venv Python 3.13.7) | **0** | **16 passed** |
| Python suite | `pytest nra-python/tests -q` (venv Python 3.13.7) | **0** | **170 passed, 1 warning** (pre-existing PyTorch read-only buffer, `pytorch.py:1244`; не маскировался) |
| Rust sampler | `cargo test -p nra-core sampler::tests --lib` | **0** | 14 passed |
| Windows targets | `rustup target list --installed` | 0 | только aarch64-darwin + wasm32-wasip1 — Windows pass не заявляется |

## 5. Регрессии QA-B1/B2/DDP — нет

- **QA-B1:** embedding/plain verify-тесты (4 шт.) зелёные в том же security_cli-прогоне; workspace 169 passed.
- **QA-B2:** fail-closed overwrite, leaf-symlink, parent-symlink-escape, confinement — зелёные.
- **DDP:** Rust sampler 14 passed + Python 170 passed (включая `test_ddp_sampler.py`: N=0, N<world, неделимое N, drop_last, seed/epoch oracle, invalid args → ValueError, panic-free `step_by`).
- **Формат/лимит:** integrity 4, security_p0 12 — bomb/лимиты/panic-free readers зелёные.

## 6. Открытые пункты (блокируют «аудит завершён», не блокируют CONDITIONAL PASS)

1. **QA-B3 code fix** не внесён: `shm_cache`/`gpu_direct` cfg-гейты остаются `not(wasm)`/`not(linux+gds)` с libc-вызовами → на Windows ожидается compile fail (статически; реальная проверка невозможна).
2. **P0-08 Windows verification:** owner-only (`rustup target add x86_64-pc-windows-msvc` — сеть).
3. **P0-02/P0-04:** HF-токен revoke + `git filter-repo` — owner-only.
4. **P0-03:** разбивка 111 dirty записей на коммиты и прогоны gates на clean checkout — owner-only.
5. **QA-B2 policy:** поведение повторного extraction (`--force`/temp+rename) — продуктовое решение; TOCTOU-остаток остаётся в threat-model как «trusted local output dir».
6. **Full-file authenticity** не заявляется: wire format не хранит файлового хэша; требует ADR.

## 7. Гигиена хода

Production-код, README, Development_Log, история git — не тронуты. Единственный созданный файл: `docs/NRA_FINAL_QA_EVIDENCE_2026-10-01.md` (этот документ). `git status --porcelain | wc -l` = 111 до и после (новый untracked-файл входит в счёт). Всё содержимое этого документа подтверждено свежими exit codes из §4; ни один отчёт исполнителей не принят без собственного прогона.
