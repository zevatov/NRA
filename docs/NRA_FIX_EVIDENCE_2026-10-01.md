# NRA Fix-этап: пакет P0 security/integrity/parser + P1 verify

- **Дата:** 2026-10-01. **Роль:** code (пакеты code-1/code-2/code-3 из `NRA_DEBUG_EVIDENCE_2026-10-01.md` §5, план `NRA_AUDIT_PLAN_2026-09-30.md`).
- **Baseline:** HEAD `63cb53a`, рабочее дерево 2.7.0 (98 записей git status), fmt/clippy/tests зелёные до правок.
- **Гарантии процесса:** ни одного reset/stash/clean/commit/push/history-rewrite; после правок `git status --porcelain | wc -l` = 103 (98 исходных + 5 новых/изменённых в этом пакете).

## 1. Реально закрытые находки (ID → фикс → тест)

| ID | Фикс | Локации | Регресс |
|---|---|---|---|
| F089/F028 (P0-01) | `safe_relative_path` (Normal-only; ParentDir/RootDir/Prefix/CurDir/NUL/`\`/drive `X:`/пустые сегменты/oversize → InvalidData); валидация на convert tar+zip, в `BetaWriter::add_file`/`add_prechunked` (API → `io::Result<()>`), в `collect_files_recursive`, при распаковке | `nra-core/src/limits.rs`, `nra-cli/src/converter.rs:70-90,99-119`, `nra-core/src/beta_writer.rs:118-150`, `nra-cli/src/main.rs:222-288` | `security_p0::safe_relative_path_*`, `evil_tar/zip_entries_are_rejected_on_convert`, `unpack_confines_files_to_output_dir` |
| F090 (P0-07) | walk по `entry.file_type()` без следования symlink; symlink-файлы не попадают в обход | `nra-cli/src/main.rs:222-247` | `symlink_loop_is_not_followed_by_pack_beta` |
| F091 (P0-07) | `fs::read(..).unwrap_or_default()` → явная ошибка с путём | `nra-cli/src/main.rs` (pack_beta) | `unreadable_file_fails_pack_beta_with_nonzero_exit` |
| F095/F008 (P0-07) | append рекурсивный с относительными id; дубликаты id (внутри партии и против архива) → ошибка до записи; дубликат-политика в `delta_pack` → `AlreadyExists` | `nra-cli/src/main.rs:830-880`, `nra-core/src/delta.rs:49-90` | `append_keeps_nested_files_and_rejects_duplicates`, `f095_delta_pack_*` |
| F000 (P0-05) | panic `beta_reader.rs:315` устранён: проверка `string_table_start > len` → InvalidData; mmap-срезы блоков через `try_from`+`checked_add`+bounds | `nra-core/src/beta_reader.rs:306-325,1198-1215,2090-2105` | `f000_panic_manifest_range_is_invalid_data_not_panic` |
| F000-класс (D6) | `manifest()` ленивый больше не `expect`: новый `try_manifest() -> io::Result<&BetaManifest>`; `to_flat_manifest` fallible | `nra-core/src/beta_reader.rs:540-590`, `async_reader.rs:108` | `f000_*`, workspace-тесты |
| F002 (P0-06) | `Vec::with_capacity(total_files)` удалён: capacity = `min(total_files, varint_data.len()/32)` + `try_reserve`; расхождение claim/decoded → InvalidData (тихая обрезка `break` устранена); CLI не достигал путь — ограничение на уровне аллокации всё равно введено | `nra-core/src/varint_manifest.rs:167-225` | `f002_varint_total_files_bounded_by_varint_data` |
| F004 (P0-06) | `zstd::decode_all` в legacy-манифесте → потоковый `Decoder.take(MAX_MANIFEST_DECOMPRESSED+1)`; новый лимит в `limits.rs` (64 МиБ) | `nra-core/src/manifest.rs:264-300`, `limits.rs:17-18` | `f004_zstd_bomb_manifest_is_bounded` |
| F003/F013 (P0-06) | LZ4: size-префикс читается и сверяется с лимитом ДО аллокации; zstd-потоки: единый `MAX_UNCOMPRESSED_BLOCK` из `limits.rs` вместо локальных 512 МиБ (устранено 8x расхождение) | `nra-core/src/codec.rs:239-324`, `compression.rs`, `limits.rs:13` | `f013_lz4_prefix_checked_before_allocation`, `codec::tests::lz4_roundtrip` (roundtrip) |
| F009 (P0-09) | все `as u32` в writer'ах заменены на `u32::try_from`→InvalidInput; `original_size > MAX_FILE_ORIGINAL` → ошибка записи | `nra-core/src/beta_writer.rs:404-470,514-580`, `delta.rs:294-315` | `f009_writer_rejects_oversize_original_size`, `f009_writer_rejects_unsafe_file_id` |
| F092/F093 (P1-08/09) | `check-beta` возвращает ненулевой exit при corrupted chunks/files; `verify-beta` сверяет BLAKE3 содержимого одночанковых файлов, собирает все отказы (не первый), проверяет coverage chunk-таблицы, exit≠0 при любом отказе; вывод «100% healthy» только при чистом отчёте | `nra-cli/src/main.rs:603-617,928-1040` | `verify_beta_fails_on_flipped_payload`, `integrity_check_detects_flipped_payload` |

Честность обещаний: вывод verify-beta больше не называет chunk-таблицу «valid binary BLAKE3» как признак здоровья; криптографической подписи в формате нет, поэтому verify проверяет только целостность содержимого (BLAKE3/CRC), не authenticity — заголовок вывода это отражает.

## 2. Совместимость wire-формата

- Формат архивов не изменён: flat V3/V4/V5, varint V6, legacy MsgPack — все roundtrip-тесты проходят (`verify_roundtrip_preserves_content_and_format_v3_v6`, `legacy_msgpack_manifest_roundtrip_within_limit`, 112 unit-тестов nra-core).
- API-изменения (внутренние, обновлены все callsites): `BetaWriter::add_file/add_prechunked → io::Result<()>`; `VarintManifest::to_flat_manifest → io::Result<FlatManifest>`; новый `BetaReader::try_manifest` (публичный, `manifest()` сохранён для совместимости). Callsites: nra-cli, nra-python (`PyValueError` на unsafe id), recovery, bench_tool, benches, examples, registry-server.
- Валидирующие изменения поведения: `convert` отвергает evil-записи (раньше exit 0), `append` отвергает дубли (раньше тихая перезапись), `pack*` ошибки на нечитаемых файлах (раньше пустые). Это целевые semantic-фиксы P0.

## 3. Проверки (команды и коды выхода)

| Проверка | Команда | Результат |
|---|---|---|
| fmt | `cargo fmt --all --check` | exit 0 |
| clippy | `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | exit 0 |
| тесты workspace | `cargo test --workspace --exclude nra-python` | exit 0; 16 suites ok, 151 passed, 0 failed (112 core lib + 12 security_p0 + 7 security_cli + rest) |
| cargo check nra-core/nra-cli | `cargo check -p nra-core -p nra-cli --all-targets` | exit 0 |
| nra-python компиляция | `cargo check -p nra-python` | требует `PYO3_PYTHON=3.13` (baseline-ограничение PyO3 0.22.6 vs Python 3.14; без изменений) |

Все коды выхода перепроверены финальным прогоном 2026-10-01 (fmt=0, clippy=0, test=0, security suites 12+7 passed, git status=104 записей — 98 исходных dirty + 6 новых/изменённых этим пакетом, включая evidence-документ).

RSS-ограничения bomb-тестов выполняются конструктивно: F002 не аллоцирует по claim; F004 обрывается на 64 МиБ распаковки (фикстура 128 МиБ нулей → InvalidData); LZ4-префикс 0xFFFFFFFF → InvalidData до аллокации.

## 4. Остающиеся риски / неохваченное (явно)

- **P0-02/P0-04 (GATED, владелец):** HF-токен в истории v2.5.0/v2.6.0; правило «не пушить теги»; filter-repo. Не тронуто — вне скоупа code.
- **P0-03:** рабочее дерево по-прежнему не закоммичено (коммиты — решение владельца; правило задачи запрещало commit).
- **P0-08:** Windows-сборка (`shm_cache`/`gpu_direct` без `cfg(unix)`) не исправлялась — windows-таргет в машине недоступен, отдельный пакет devops-2.
- **P1-16 (DDP ZeroDivision в `nra-python/pytorch_ddp.py`)** — не входил в данный пакет (Python-сторона), остаётся открытым.
- **F061-класс:** `shm_cache` компилируется безусловно — не тронуто (тот же P0-08).
- Многочанковые файлы в `verify-beta` проверяются CRC-блоков+размером, но не поэлементным BLAKE3 (хранится один хэш на чанк в multi-chunk манифесте V2; одночанковые flat/varint проверяются полноценно).
- Python-тесты (`pytest nra-python`) не прогонялись: maturin-сборка требует venv-контекст; Rust-сторона пакета покрыта cargo-тестами.
- Symlink-target в output: `write_confined_file` удаляет предсуществующий entry (в т.ч. symlink) перед записью; жёсткая политика `O_NOFOLLOW` через openat2 недоступна на macOS — учтено в ограничениях.

## 5. Изменённые файлы (сводка)

- `nra-core/src/`: `limits.rs` (+safe_relative_path, MAX_MANIFEST_DECOMPRESSED, тесты), `beta_reader.rs` (bounds, try_manifest), `beta_writer.rs` (checked u32, Result-API, id-валидация), `varint_manifest.rs` (bounded fallible decode), `manifest.rs` (streaming zstd), `codec.rs` (LZ4 prefix, единые лимиты), `compression.rs` (единый лимит), `delta.rs` (дубликаты, checked u32), `recovery.rs` (checked offsets, unsafe-id skip), `async_reader.rs`, `bit_slicer.rs` (tests)
- `nra-cli/`: `src/main.rs` (extract confinement, unpack/append/verify/check), `src/converter.rs` (валидация tar/zip), `Cargo.toml` (+blake3, tempfile), `tests/security_cli.rs` (новый)
- `nra-core/tests/security_p0.rs` (новый), `Cargo.toml` (+zstd dev-dep)
- `nra-python/src/lib.rs`, `bench_tool/src/bin/benchmark_v4_hypotheses.rs`, `nra-core/benches/read_benchmark.rs`, `nra-core/examples/wasm_edge_rag.rs`, `nra-core/tests/e2e_server.rs` — обновление callsites
