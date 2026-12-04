# NRA Quality Gate: независимая приёмка пакетов 2026-10-01

- **Роль:** debug (QA). Отчёты исполнителей использованы как карта скоупа, не как доказательства; все выводы ниже — собственные прогоны и чтение diff/кода.
- **Базис:** HEAD `63cb53a`, дерево dirty сохранено: `git status --porcelain | wc -l` = 108 (88 modified: +5794/−2843; 20 untracked). Никаких reset/stash/clean/commit/push; production-код в этом ходе не менялся.
- **Метод:** memo_exec для shell/тестов; временные QA-пробники ставились в `nra-cli/tests/`, прогонялись, затем удалялись (копии в `.audit-sandbox/qa_*_probe.rs`).

## 1. Вердикты по пакетам

| Пакет | Вердикт | Основание |
|---|---|---|
| code-1/2/3 (FIX_EVIDENCE: parser/security/writer/verify) | **PASS с 1 blocker в verify-beta** | fmt/clippy/tests зелёные; evil tar/zip/traversal отклоняются; bombs ограничены; НО verify-beta даёт false positive на embedding-файлах (§3, QA-B1) |
| devops (DEVOPS_EVIDENCE) | **PASS как подготовка; P0-08 честно не закрыт** | Windows target отсутствует (`rustup target list --installed`: только aarch64-darwin, wasm32); release-gated `--no-default-features` — разумно; macOS-замены Windows-pass в документе не заявлено |
| DDP fix (DDP_FIX_EVIDENCE, P1-16/F071) | **PASS** | Независимо: свежий `maturin develop` (nra-2.7.0 cp313, exit 0) + `pytest nra-python/tests` = 170 passed; Rust `sampler.rs` валидирует world/rank до `step_by` (panic-free), 14 unit-тестов |

## 2. Независимые проверки — команды и коды

| Проверка | Результат (мой прогон) |
|---|---|
| `cargo fmt --all -- --check` | exit 0 |
| `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | exit 0 |
| `cargo test --workspace --exclude nra-python` | exit 0; **153 passed** (core lib 117, security_p0 12, security_cli 7, integrity 4, v2_features 4, e2e_server 2, registry-server 6, tensor 1) |
| `maturin develop` (Python 3.13.7 venv, PYO3_PYTHON задан) | exit 0, fresh wheel `nra-2.7.0-cp313` (не старый wheel) |
| `pytest nra-python/tests -q` | **170 passed, 1 warning** (pre-existing PyTorch read-only buffer, `pytorch.py:1244`), exit 0 |
| `pytest bench/harvest/tests -q` | **16 passed**, exit 0 |
| `cargo test -p bench_tool --all-targets` | компиляция ok, 0 тестов в bench_tool (harness-покрытие в Python-части выше) |
| Rust sampler | `validate_shard_args` отклоняет `world_size=0`/invalid rank/блок-параметры до `step_by`; panic невозможен через API |
| Python 3.14 | не запускался (известное ограничение PyO3 0.22.6); 3.13 выполнен |

Bomb/лимиты (по коду, подтверждено тестами 153): `limits.rs` — единые `MAX_UNCOMPRESSED_BLOCK`/`MAX_MANIFEST_DECOMPRESSED`; LZ4-префикс сверяется до аллокации; varint `total_files` ограничен размером varint-данных + `try_reserve`; zstd-манифест стримится с обрывом на 64 МиБ.

## 3. Blockers (точные)

**QA-B1 (P1, verify-beta false positive — эмпирически воспроизведён).**
Writer хэширует **transposed**-данные: `dedup.rs:109-118` (`chunk_data_raw` → `transpose_bytes_if_embedding` для `.f32/.emb/.embeddings`). `verify-beta` (`main.rs:978-987`) сверяет BLAKE3 от **сырых** `read_file`-данных. Мой пробник: pack здорового `vec.emb` (256×f32) → `verify-beta` exit≠0, `content hash mismatch for 'vec.emb' (BLAKE3)`. Любой одночанковый embedding-файл «повреждает» здоровый архив.
Минимальный фикс (~3 строки, `main.rs:978`): хэшировать `transpose_bytes_if_embedding(id, &data).unwrap_or(data)` — тот же вход, что в writer. Регресс: roundtrip `.emb` + verify==ok.

**QA-B2 (P2, деструктивная политика extraction — эмпирически подтверждена).**
`write_confined_file` (`main.rs:279-288`) **удаляет предсуществующий entry без различения типов**: обычный файл пользователя молча перезаписывается архивным (наблюдение: `file_after="ARCHIVED"`, unpack ok=true, без предупреждений). Если archive-entry совпадает по id с пользовательским output-файлом — данные теряются тихо. Политика «перезапись легальна» допустима для повторного unpack того же архива, но должна быть: (а) явно задокументирована, (б) в идеале — семантика temp+rename и/или ошибка без `--force`. Owner decision.
**TOCTOU-остаток (фиксируется, не устраняется этим кодом):** окно между `safe_extract_path`→`remove_file`→`fs::write`; также `canonicalize`-проверка родителя в `safe_extract_path` (main.rs:258-273) устаревает до записи. На Linux полный фикс — openat2 `RESOLVE_NO_SYMLINKS`; на macOS недоступен (уже отмечено в FIX_EVIDENCE §4) — остаток легитимен, но должен остаться в threat-model как «trusted local output dir».

**Позитив extraction (эмпирически, 4 прогона):** предсуществующий leaf-symlink наружу НЕ переходит (victim не перезаписан, symlink снят); symlink-каталог внутри output → fail-closed (`ok=false`, ничего снаружи не создано); `output`-root symlink → предсказуемая канонизация в реальный каталог; `../`/abs/`C:`/пустые сегменты/NUL/oversize отклонены `safe_relative_path` (unit 6+ tests) и не создают output (security_p0 12 passed).

**QA-B3 (P0-08, не закрыт; минимальный code fix определён).**
- `nra-core/src/lib.rs:22-23`: `shm_cache` гейтится только `#[cfg(not(target_family = "wasm"))]`; сам `shm_cache.rs:1` — `#![cfg(not(wasm))]`, но внутри `libc::shm_open/shm_unlink/mmap` (строки 137,151,193,304) → на Windows **compile fail**. Фикс: `#[cfg(unix)]` на модуль в `lib.rs` + Windows-stub (no-op cache, как wasm-ветка `lib.rs:26-93`).
- `gpu_direct.rs:66-74,163-169`: fallback-ветка `not(linux+gds) and not(wasm)` использует `libc::posix_memalign/free` → включает Windows → compile fail. Фикс: расщепить на `cfg(unix)` (posix_memalign) и Windows-ветку через `std::alloc` с align 16384.
- `io_uring_reader.rs`, `gpu_decompress.rs` — уже корректно `cfg(target_os="linux")`.
**Windows pass НЕ объявляется:** `x86_64-pc-windows-msvc` в машине отсутствует, probe exit 101 (нет stdlib); после фикса обязателен реальный `cargo check --target x86_64-pc-windows-msvc` (нужен network/owner для `rustup target add`).

**QA-B4 (известный gap, не регрессия):** multi-chunk файлы в verify-beta проверяются только CRC-блоков+size, BLAKE3 пропускается (ветка `== 1` чанк). Совпадение hash-схемы по чанкам позволило бы сверять конкатенацию; сейчас gap задокументирован честно.

## 4. Остальное по чек-листу

- **Malformed readers:** F000-класс закрыт (`try_manifest`, bounds, InvalidData вместо panic — тест `f000_panic_manifest_range_is_invalid_data_not_panic` зелёный); async/legacy/fallback readers: legacy MsgPack roundtrip-within-limit зелёный; panic-free подтверждён прогоном 153 тестов; untrusted counts: `checked_len`+`try_reserve` везде на путях аллокации.
- **API compat:** `BetaWriter::add_file→io::Result<()>`, `to_flat_manifest→Result`, `sampler::*→Result` — breaking, но все callsites обновлены (workspace компилируется, clippy -D warnings=0); `manifest()` сохранён для совместимости.
- **Aggregate content checks:** check-beta/verify-beta агрегируют все отказы, exit≠0 (F092/F093 зелёные, код main.rs:603-613,1022-1038 подтверждён).
- **Sampler edge cases:** N=0, N<world, неделимое N, drop_last, seed/epoch — 96+ тестов DDP зелёные; native padding-семантика задокументирована как DistributedSampler-совместимая.
- **Опасные бомбы:** все bomb-тесты constructивно ограничены (не аллоцируют по claim/префиксу); RSS-риск отсутствует.

## 5. Owner-only (действительно не автоматизируемо)

1. P0-02/P0-04: HF-токен в истории v2.5.0/v2.6.0 — revoke/rotate + `git filter-repo`, push-теги под запретом.
2. P0-03: разбить dirty tree на коммиты и прогнать gates на clean checkout (все фиксы сейчас существуют только в рабочем дереве).
3. Windows: `rustup target add x86_64-pc-windows-msvc` (сеть) + после QA-B3 фикса реальный `cargo check`.
4. Policy QA-B2: перезапись/`--force`/ошибка — продуктовое решение.

## 6. Следующие code-задачи (минимальные, приоритет)

1. **QA-B1:** verify-beta — BLAKE3 от transposed-входа для embedding-id (main.rs:978) + регресс roundtrip `.emb`.
2. **QA-B3:** `#[cfg(unix)]` для `shm_cache` (+stub) и `gpu_direct` fallback-ветки (+Windows `std::alloc` ветка).
3. **QA-B2:** политика перезаписи extraction (warn/`--force`/temp+rename) по решению owner; TOCTOU остаётся задокументированным остатком.
4. **QA-B4 (backlog):** per-chunk BLAKE3 для multi-chunk в verify-beta.

## 7. Гигиена хода

Пробники `qa_probe.rs`/`qa_verify_probe.rs`/`qa_verify_text.rs` удалены из `nra-cli/tests/` после прогонов (после удаления: `cargo test -p nra-cli` = 7 passed security_cli, дерево 108 записей, qa-файлов в status нет). Копии пробников и все наблюдения — `.audit-sandbox/qa_extract_probe.rs`, `.audit-sandbox/qa_verify_probe.rs`. Production-код не менялся.
