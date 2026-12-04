# NRA QA-B4 fix: per-chunk BLAKE3 для multi-chunk verify-beta

- **Дата:** 2026-10-01. **Роль:** code. **Базис:** HEAD `63cb53a`, рабочее дерево сохранено (`git status --porcelain | wc -l` = 110 после хода; было 109 — 1 новый untracked `docs/NRA_DEVELOPER_SYSTEM_PROMPT.md`, появившийся вне этого хода, не тронут; evidence-документ добавлен). Никаких reset/stash/clean/revert/commit/push/history-rewrite.
- **QA-запись-источник:** [`NRA_QA_EVIDENCE_2026-10-01.md`](NRA_QA_EVIDENCE_2026-10-01.md) §3 QA-B4: «multi-chunk файлы в verify-beta проверяются только CRC-блоков+size, BLAKE3 пропускается».

## 1. Реальный wire-контракт (установлен чтением кода, не изменён)

- Writer хэширует **каждый CDC-чанк канонического потока отдельно**: [`dedup.rs:209`](../nra-core/src/dedup.rs) `blake3::hash(chunk_data)` в цикле FastCDC [`chunk_data`](../nra-core/src/dedup.rs); **полного файлового хэша в wire format нет** — [`BetaFileRecord`](../nra-core/src/manifest.rs) хранит только `id`, `original_size`, `chunks: Vec<[u8; 32]>`.
- Канонический вход — тот же, что в QA-B1: embedding-файлы (`.f32/.emb/.embeddings`) чанкуются и хэшируются **транспонированными** через `canonical_bytes` ([`dedup.rs`](../nra-core/src/dedup.rs), введён в QA-B1 fix).
- Две формы манифеста: **flat** (все файлы ровно по 1 чанку — `can_use_flat` в [`beta_writer.rs`](../nra-core/src/beta_writer.rs)) без chunk_table; **MsgPack** — с chunk_table (`BetaChunkRecord`: hash/offset/compressed_size/original_size/inner_offset/crc32) и дедуп-хранилищем чанков.
- **Следствие для verify:** full-file claim невозможен без изменения wire format (ADR); корректная проверка — per-chunk BLAKE3 + консистентность recipe↔payload (конкатенация чанков обязана воспроизводить канонический поток байт-в-байт). Claim остаётся per-chunk; authenticity не заявляется.

## 2. Изменения (минимальные, без wire-format-правок)

- [`nra-core/src/beta_reader.rs:1314`](../nra-core/src/beta_reader.rs) — `read_chunk` стал `pub` (был приватным; verify обязан уметь прочитать ровно один чанк по хэшу, память = один чанк ≤ CDC_MAX_SIZE 64 KiB, без аллокации всего файла). Тело не менялось: CRC блока проверяется в `get_or_load_block` как раньше.
- [`nra-cli/src/main.rs:991`](../nra-cli/src/main.rs) — ветка Phase 1b verify-beta переписана:
  - канонизация `canonical_bytes(file_id, &data)` — общим helper'ом QA-B1 (fallible: битый embedding → отказ, не тихий откат);
  - **flat-манифест** ([`main.rs:1014`](../nra-cli/src/main.rs)) — ровно 1 чанк = весь канонический поток: `blake3::hash(canonical)` vs `chunks[0]` (чанков в flat нет — сравнить больше не с чем; это честный контракт flat-формы);
  - **MsgPack-манифест** — цикл по `file_record.chunks`: `read_chunk(hash)` → BLAKE3 vs ожидаемый хэш → посегментная сверка байт чанка против канонического потока (`cursor`), детект «recipe/payload divergence» (перекрытие/недобор длины). Все отказы агрегируются в `hash_failures` с ненулевым exit (семантика F093 сохранена);
  - CRC/size-проверки не тронуты (внутри `read_file`/`read_chunk`); итоговое сообщение: «per-chunk BLAKE3» ([`main.rs:1147`](../nra-cli/src/main.rs)).
- [`nra-cli/tests/security_cli.rs:686`](../nra-cli/tests/security_cli.rs) — +5 regression-тестов (§4).

## 3. Проверки (фактические команды, exit codes)

| Проверка | Команда | Результат |
|---|---|---|
| fmt | `cargo fmt --all -- --check` | exit 0 |
| clippy | `CARGO_INCREMENTAL=0 cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | exit 0 |
| тесты workspace | `CARGO_INCREMENTAL=0 cargo test --workspace --exclude nra-python` | exit 0; **169 passed** (core lib 121, security_cli **19** [14+5], security_p0 12, integrity 4, v2_features 4, e2e_server 2, registry-server 6, tensor 1) |
| targeted | `cargo test -p nra-cli --test security_cli` | exit 0; **19 passed** |
| Red-Green | revert per-chunk ветки (`if true || …`) → `cargo test … security_cli verify_beta` | **3 FAILED** (multichunk plain/embedding/positions) → restore → **19 passed** — тесты реально ловят отсутствие фикса |
| dirty diff | `git status --porcelain \| wc -l` | 110 (109 до хода; +1 untracked вне этого хода) |

## 4. Regression-покрытие QA-B4 (все в security_cli.rs)

1. `verify_beta_passes_on_valid_multichunk_plain_archive` (строка 741) — 300 KiB LCG-данные → десятки чанков (фикстура проверяет `recipe>1`), verify ok.
2. `verify_beta_passes_on_valid_multichunk_embedding_archive` (767) — 200k f32 `.emb`, multi-chunk **транспонированного** потока, verify ok.
3. `verify_beta_fails_on_corrupted_multichunk_first_middle_last` (795) — флип 8 байт сжатого блока **первого/среднего/последнего** чанка → 3× ненулевой exit.
4. `verify_beta_fails_on_truncated_archive` (851) — усечение хвоста на 1 KiB → отказ (не тихий успех).
5. `verify_beta_fails_on_payload_replaced_with_consistent_crc` (880) — payload подменён, **CRC32 в манифесте пересчитан** под новое содержимое (raw-mode flat: несжатый манифест, None-кодек) → CRC-защита обойдена, отказ приходит именно из BLAKE3-ветки (stderr содержит `content hash mismatch`). Валиден и одночанковый (existing QA-B1 тесты: embedding/plain/corrupt ×4, flipped payload) и single-chunk plain/embedding — весь набор 19 зелёный.

## 5. Память и untrusted-данные

- Verify держит в памяти: прочитанный файл (`read_file`, как раньше, ≤ `MAX_FILE_ORIGINAL`, checked), канонический Cow (для embedding — вторая копия потока) и **один чанк за раз** (`read_chunk`); накопления реконструированного файла нет. Bounded.
- `unwrap`/`expect` на untrusted данных в verify отсутствуют: все ошибки читателя/канонизации/сверки — в `hash_failures` с агрегированным ненулевым exit; `expect` в тестах — только на собственных фикстурах.

## 6. Остатки (не закрыты этим ходом, честно)

- **Full-file authenticity не заявляется и не предоставляется:** wire format не хранит файлового хэша; введение потребует ADR + миграции манифеста (owner).
- **Flat-манифест:** single-chunk BLAKE3 сверяется против recipe-хэша, chunk_table нет — отдельная сверка «хэш присутствует в таблице» для flat неприменима по построению (Phase 2 продолжает проверять MsgPack-рефы).
- **Канонизация требует файла целиком** (`read_file` → `canonical_bytes`): per-chunk поток при streaming-чтении не доступен без нового reader-API (bounded-чанки читать можно, но канонический транспонированный поток собирается целиком); текущая память = 2× размер файла для embedding, 1× для plain — как до хода.
- **QA-B3 (Windows compile), QA-B2 (extraction policy), owner-only пункты** (P0-02/04 токен, P0-03 разбивка dirty-дерева) — вне скоупа, см. [`NRA_QA_FIX_EVIDENCE_2026-10-01.md`](NRA_QA_FIX_EVIDENCE_2026-10-01.md) §4.
- Аудит в целом **не объявляется завершённым**.

## 7. Изменённые в этом ходе файлы

- `nra-core/src/beta_reader.rs` — `pub` у `read_chunk` (строка 1314).
- `nra-cli/src/main.rs` — verify-beta Phase 1b (строки 991–1092), сообщение об успехе (1147).
- `nra-cli/tests/security_cli.rs` — +5 тестов QA-B4 (строки 686–986), фикстуры `qa_b4_*` (689–736).
- `docs/NRA_QA_B4_FIX_EVIDENCE_2026-10-01.md` — этот документ (новый).
