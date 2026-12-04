# NRA QA-fix: QA-B1 (verify-beta embedding false positive) + QA-B2 (extraction overwrite policy)

- **Дата:** 2026-10-01. **Роль:** code. Базис: HEAD `63cb53a`, рабочее дерево сохранено (исходный dirty count в этом ходе: `git status --porcelain | wc -l` = 109; после правок — 109, тот же набор записей: файлы уже были dirty, новых untracked не появилось; evidence-документ добавляется в `docs/`).
- **Гарантии процесса:** ни одного reset/stash/clean/revert/commit/push/history-rewrite; unrelated dirty work не тронуто. Shell/тесты — memo_exec.

## 1. QA-B1: verify-beta ↔ writer единый канонический hash-вход

**Контракт writer (было и осталось):** embedding-файлы (`.f32/.emb/.embeddings`) хэшируются и чанкуются в транспонированном виде (`dedup.rs`: `chunk_data_raw`/`chunk_data` → `bit_slicer::transpose_bytes_if_embedding`). **Verify был:** BLAKE3 от сырых `read_file`-данных → false positive на любом одночанковом embedding-файле (воспроизведён QA).

**Фикс:** общий fallible helper в core, обе стороны используют его без дублирования логики:

- `nra-core/src/dedup.rs:109` — `pub fn canonical_bytes(file_id, data) -> io::Result<Cow<[u8]>>`: не-embedding → сырые байты; embedding → транспонированные; **повреждённый embedding (непустой, длина не кратна 4) → `InvalidData`** (никаких `unwrap_or`-откатов). Пустой embedding легален.
- `chunk_data_raw`/`chunk_data` → `io::Result<...>`, построены на `canonical_bytes`; `ChunkStore::ingest` → `io::Result<FileRecipe>`.
- `nra-core/src/bit_slicer.rs:102` — `pub fn is_embedding_id` (единое правило расширений; `transpose_bytes_if_embedding`/`untranspose_bytes_if_embedding` на нём же).
- Callsites обновлены: `beta_writer.rs:118` (`add_file`), `delta.rs:107` (delta append), `stream_writer.rs:97`, `nra-cli/src/main.rs:493` (pack-beta rayon-батч), `nra-cli/src/converter.rs:138` (convert tar/zip батч).
- `nra-cli/src/main.rs:975` (verify-beta, ветка 1-чанка) — теперь `canonical_bytes(file_record.id, &data)?` → ошибка канонизации = hash_failure; BLAKE3 от того же входа, что writer.
- Экспорт: `nra-core/src/lib.rs:114` (`is_embedding_id`, `canonical_bytes`).
- **Wire format не изменён** (хэши/чанки пишутся как раньше для валидных данных); authenticity не заявляется.

### Regression-тесты QA-B1

- unit (`nra-core/src/dedup.rs::tests`): `canonical_bytes_passthrough_non_embedding`, `canonical_bytes_transposes_valid_embedding` (hash == BLAKE3(canonical)), `canonical_bytes_rejects_misaligned_embedding` (InvalidData; 7-байтовый `.f32`/`.embeddings`), `canonical_bytes_allows_empty_embedding` — **4 passed**.
- CLI (`nra-cli/tests/security_cli.rs`): `verify_beta_passes_on_valid_embedding_archive` (pack 256×f32 `.emb` → verify ok — точный QA-сценарий), `verify_beta_passes_on_valid_plain_archive`, `verify_beta_fails_on_corrupted_embedding_payload` (флип 8 байт payload → fail), `verify_beta_fails_on_corrupted_plain_payload` (негатив-контроль) — **security_cli 14 passed** (7 старых + 7 новых).
- **Multi-chunk policy (QA-B4) не ухудшена:** правка только в ветке `chunks.len() == 1`; multi-chunk по-прежнему проверяется CRC-блоков+size, gap честно задокументирован.

## 2. QA-B2: extraction fail-closed вместо молчаливой перезаписи

**Было:** `write_confined_file` безусловно `remove_file` любого предсуществующего entry (файл пользователя или leaf-symlink) → тихая потеря данных.

**Фикс** (`nra-cli/src/main.rs:279`, policy по существующему API без новых флагов):

- предсуществующий **обычный файл** → `io::ErrorKind::AlreadyExists`, exit≠0, файл сохранён байт-в-байт;
- предсуществующий **leaf-symlink** → явная ошибка (refusing to overwrite existing symlink), symlink и его цель не тронуты;
- защита от parent-symlink, traversal, abs/Windows-path не изменена (в `safe_extract_path`/`safe_relative_path`, регресс-тесты зелёные);
- существующие архивы и повторный extraction получают **детерминированный ненулевой результат** (определённая ошибка, не молчаливый успех);
- unrelated extraction semantics не менялись (unpack/unpack-beta/extract-пути через те же helpers).

### Regression-тесты QA-B2 (`security_cli.rs`)

- `unpack_refuses_to_overwrite_existing_file` (1-й unpack ok, повторный fail, контент сохранён);
- `unpack_refuses_to_overwrite_existing_leaf_symlink` (unix; symlink жив, victim не перезаписан);
- `unpack_parent_symlink_escape_still_blocked` (unix; F028-семантика не сломана);
- плюс существующие `unpack_confines_files_to_output_dir`, `symlink_loop_is_not_followed_by_pack_beta` — зелёные.

**TOCTOU-остаток (честно):** окно между `symlink_metadata`/`canonicalize` и `fs::write` не устранено; на macOS openat2/RESOLVE_NO_SYMLINKS недоступны. Модель угроз остаётся «trusted local output dir»; полный фикс — Linux openat2 (owner/backlog).

## 3. Проверки (фактические команды, exit codes)

| Проверка | Команда | Результат |
|---|---|---|
| fmt | `cargo fmt --all -- --check` | exit 0 |
| clippy | `CARGO_INCREMENTAL=0 cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | exit 0 |
| тесты workspace | `CARGO_INCREMENTAL=0 cargo test --workspace --exclude nra-python` | exit 0; **168 passed** (core lib 121 [117+4 canonical], security_p0 12, security_cli 14 [7+7], integrity 4, v2_features 4, e2e_server 2, registry-server 6, tensor 1 и др.) |
| targeted | `cargo test -p nra-core --lib canonical` → 4 passed; `cargo test -p nra-cli --test security_cli` → 14 passed | exit 0 |
| dirty diff | `git status --porcelain \| wc -l` | 109 (до хода 109; новые production-изменения поверх уже-dirty файлов, unrelated не тронут) |

**Совместимость:** API `ChunkStore::ingest`/`chunk_data*` стали fallible — все callsites в workspace обновлены и компилируются (clippy -D warnings=0); wire format не изменён (все roundtrip-тесты зелёные).

**Инцидент вне git-дерева:** при прогоне диск был переполнен (100%, os error 28) — удалён только `target/debug/incremental` (2.7 GiB, восстановимый кэш); на рабочее дерево/историю не влияет.

## 4. Остатки (не закрыты этим ходом)

- **QA-B3 (P0-08, Windows compile):** `shm_cache` (`#[cfg(not(wasm))]` + libc), `gpu_direct` fallback (`posix_memalign`) — фикс определён QA, не входил в скоуп; реальный `cargo check --target x86_64-pc-windows-msvc` требует `rustup target add` (сеть/owner).
- **QA-B4 (backlog):** multi-chunk BLAKE3 в verify-beta (сейчас CRC+size).
- **Owner-only:** P0-02/P0-04 (HF-токен в истории → revoke + filter-repo), P0-03 (разбить dirty tree на коммиты), policy-решения по `--force` для повторного extraction, Windows target.
- **Python API не затронут** — `nra-python` вызывает `BetaReader::read_file` (не `chunk_data*`), поэтому pytest-прогон не требовался; Rust-сторона покрыта workspace-тестами.

## 5. Изменённые в этом ходе файлы

`nra-core/src/`: `dedup.rs` (canonical_bytes + Result-API + 4 теста), `bit_slicer.rs` (is_embedding_id), `lib.rs` (экспорты), `beta_writer.rs`, `delta.rs`, `stream_writer.rs` (callsites), `beta_reader.rs` (фикстура теста: `.emb`-данные выровнены до кратности 4 — 40 байт, семантика теста сохранена).
`nra-cli/src/`: `main.rs` (verify canonical input; write_confined_file fail-closed; pack-beta callsite), `converter.rs` (callsite).
`nra-cli/tests/security_cli.rs`: +7 regression-тестов (QA-B1 ×4, QA-B2 ×3).
