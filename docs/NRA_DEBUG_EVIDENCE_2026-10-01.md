# NRA Debug-этап аудита: baseline и воспроизведение P0/P1

- **Дата:** 2026-10-01. **Роль:** debug (этап 1 — baseline и независимая перепроверка, без правок production-кода).
- **Объект:** репозиторий `nra/`, HEAD `63cb53a` (v2.6.0, «Release v2.6.0 - Trust Sprint»), рабочее дерево 2.7.0 не закоммичено.
- **Среда:** macOS aarch64, rustc/cargo 1.95.0, clippy 0.1.95, rustfmt 1.9.0, git 2.54.0, Python 3.14.7 (homebrew) + uv-venv 3.13 для nra-python.
- **Sandbox:** `/Users/stanislav/Проекты/NRA/.audit-sandbox/` (rsync-копия без `.git`/`target`/`.fonts*`); fixtures и артефакты там же, вне tracked дерева. Единственные записи вне sandbox: `target/debug/nra-cli` (общий Cargo target) и helper `.agit-tmp/zstd_bomb_helper.rs`.

## 1. Baseline

| Проверка | Команда | Результат |
|---|---|---|
| HEAD | `git rev-parse HEAD` | `63cb53a657957ece60b2c4a37c2bf136cf566850` (2026-06-18) |
| Статус | `git status --porcelain \| wc -l` | 98 записей; 84 файла, +4823/−2620 |
| Untracked | `git status --porcelain` | `bench/`, `docs/NRA_AUDIT_PLAN_2026-09-30.md`, `nra-core/src/limits.rs` (нет в HEAD!) и др. |
| Remote | `git branch -r`, `git tag` | только `origin/main`, `origin/dev`; локальные теги v1.0.2…v2.6.0 не на remote |
| Формат дерева | `cargo fmt --check` | exit 0 |
| Clippy workspace | `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | exit 0 (зелёный в рабочем дереве) |
| Rust-тесты | `cargo test --workspace --exclude nra-python` | exit 0, все suites ok |
| Python | `pytest nra-python/tests -q` (venv 3.13 + `maturin develop`) | exit 0, **84 passed** |
| Clippy nra-python | `cargo clippy -p nra-python --all-targets` | 60 warnings, 0 errors (при `PYO3_PYTHON`=3.13) |

Ключевое отличие от плана (P0-03): с тех пор как план фиксировал «HEAD красный по clippy» (`git show HEAD:nra-core/build.rs:12` содержит `.args(&[`), рабочее дерево уже содержит исправление `.args([`; fmt+clippy+tests рабочего дерева зелёные. Проблема P0-03 остаётся в силе как «работа не закоммичена»: `nra-core/src/limits.rs` — untracked, то есть на HEAD его нет, и чистый checkout HEAD по-прежнему не имеет лимитов.

## 2. Секреты (redacted, без значений)

- **Рабочее дерево:** `grep -rlE 'hf_[A-Za-z0-9]{20,}' scratch/*.py deploy_and_test.py SECURITY.md` — 0 файлов. Токена в рабочей копии нет.
- **История:** `git log --all -G 'hf_[A-Za-z0-9]{30,}' --format='%h %s'` → 2 коммита: `63cb53a` (v2.6.0, HEAD, тег) и `cdeae38` (v2.5.0, тег). `git grep -c` подтверждает по 1 вхождению в 5 файлах `scratch/` (63cb53a) и 1 в `scratch/upload_to_hf.py` (cdeae38).
- **Remote:** `git merge-base --is-ancestor 63cb53a origin/main` → exit 1: коммит с токеном **не** предок origin/main; тегов v2.x на remote нет. Окно утечки открыто только при push локальных тегов/main (P0-02, P0-04 подтверждены по состоянию).

## 3. Воспроизведения (sandbox, CLI 2.7.0 debug)

Сборка: `cargo build -p nra-cli` в rsync-копии — OK. CLI-команды: `convert`, `unpack`, `unpack-beta`, `pack-beta`, `append`, `check-beta`, `verify-beta`, `info-beta`.

### P0-01 Zip-slip — ПОДТВЕРЖДЁН (F089/F028)
- Фикстуры: `evil.tar` (записи `../escape_tar.txt`, `/tmp/nra-audit-abs/abs_tar.txt`), `evil.zip` (`../escape_zip.txt`), созданы Python tarfile/zipfile.
- `convert -i fixtures/evil.tar -o out_t.nra` → exit 0, «Successfully converted». Имена `../…` и абсолютные попадают в манифест как есть.
- `unpack-beta -i out_t.nra -o ub_out` → exit 0; **`escape_tar.txt` создан в родителе `ub_out`** (16 байт), **`/tmp/nra-audit-abs/abs_tar.txt` создан по абсолютному пути вне sandbox**. Контроль: чистый `beta.nra` распаковывается корректно (`ub_ctrl/a.txt`, `ub_ctrl/sub/b.txt`).
- Локации: запись id без проверки — `nra/nra-cli/src/converter.rs:73,102`; распаковка `output.join(file_id)` — `nra/nra-cli/src/main.rs:308,672`; в ядре только лимит длины `MAX_PATH` (`nra/nra-core/src/beta_reader.rs:274-279,317-322`).

### P0-05 Паника на malformed — ПОДТВЕРЖДЁН (F000)
- Фикстура: 32-байтный заголовок `NRA\0` v3 + 48-байтовый манифест `NRA\x03` с `records_size=0x00FFFFFF` по смещению 28.
- `info-beta -i fixtures/f000_panic.nra` → **exit 101**, `panicked at nra-core/src/beta_reader.rs:315:48: range start index 16777263 out of range for slice of length 48`.
- Точная строка: `nra/nra-core/src/beta_reader.rs:315` (`&manifest_buf[string_table_start..]`), `checked_add` есть на `:306-309`, но нет сравнения с `manifest_buf.len()`.

### P0-06 OOM/бомбы — ПОДТВЕРЖДЁН частично, с уточнениями
- **F004 zstd-бомба в legacy-манифесте** (`NRA\x02` → `manifest.rs:267` `zstd::decode_all` без лимита): бомба 32 785 байт (сжатие 128 MiB нулей, level 19) → **peak RSS 1 223 573 504 байт (1.14 GiB)** до ошибки msgpack-парсинга. `MAX_MANIFEST_BYTES`=64 MiB сжатых даёт потенциал ~50–60 ГБ. Локация: `nra/nra-core/src/manifest.rs:264-274`.
- **F002 `with_capacity(total_files)`** (`varint_manifest.rs:169`): через CLI **не достигается** — `open()` для v6 читает только заголовок/строковую таблицу, `manifest()` ленивый, `unpack-beta` 0-файловый архив прошёл с RSS 13 МБ. Путь реален только через `manifest()`/`to_flat_manifest()` (вызовы: `nra/nra-core/src/beta_reader.rs:535`, `nra/nra-core/src/async_reader.rs:108`) и через `PanicException` в Python. Дефект в коде есть (`Vec::with_capacity(self.total_files as usize)` до валидации), но CLI-триггер слабее, чем в плане. Тест фикстурой `f002_oom.nra` приложен.
- **F013 лимиты разъехались — ПОДТВЕРЖДЕНО статикой:** `nra/nra-core/src/limits.rs:13` `MAX_UNCOMPRESSED_BLOCK = 64 МиБ` против локального `MAX_DECOMPRESSED = 512 МиБ` в `nra/nra-core/src/codec.rs:241,292` и `nra/nra-core/src/compression.rs:10`. Порядок проверки LZ4 неверен: `decompress_size_prepended` аллоцирует до сравнения с лимитом (`codec.rs:291-307`).

### P0-07 Тихая потеря данных — ПОДТВЕРЖДЁН (F091/F090/F095)
- **F091:** файл с `chmod 000` попал в архив; `unpack-beta` создал `ub091/secret.txt` **0 байт**, pack exit 0, unpack exit 0. Локации: `nra/nra-cli/src/main.rs:433,770` (`fs::read(..).unwrap_or_default()`).
- **F090:** `pack-beta` каталога с `ln -s /etc/hosts` и петлёй `sub/loop -> ..` → exit 0, «Total files: 64» (экспоненциальный обход петли), symlink-цели включаются.
- **F095 + дубль-id:** `pack-beta src2` (a.txt, sub/b.txt) затем `append -i more -a app.nra` (a.txt обновлён, sub/c.txt) → exit 0, «appended 1 files»; на диске после распаковки только `a.txt, sub/b.txt`; **`sub/c.txt` потерян**, запись `a.txt` молча перезаписана (`cat` даёт новое содержимое `a2`). Локация: `nra/nra-cli/src/main.rs:765-774` (обход только верхнего уровня), `nra/nra-core/src/delta.rs:203-212` (нет проверки дублей).

### P0-08 Windows — НЕДОСТУПНО на этой машине
- `rustup target list --installed` → только `aarch64-apple-darwin`, `wasm32-wasip1`; `x86_64-pc-windows-msvc` не установлен. Это **platform-unavailable**, не failure. Статическая часть F061 не опровергнута: `nra/nra-core/src/lib.rs:22-23` компилирует `shm_cache` без `cfg(unix)`; `shm_open/fstat/mmap` в `shm_cache.rs:102-151` — POSIX-only.
- Компенсирующая проверка: `cargo check` wasm-цели проходит (workspace собран целиком на macOS).

### P0-09 Усечение u32 — ПОДТВЕРЖДЕНО статикой (F009)
- `grep -n 'as u32' nra/nra-core/src/beta_writer.rs` → `:409,410` (`inner_offset/stored_len`), `:434` (`original_size`), `:491`; проверок `u32::try_from`/лимитов при записи нет. Живое воспроизведение требует записи >4 ГиБ — вне бюджета sandbox, фикс оставлен пакету исправлений.

### P1-08/09 CLI врёт о результате — ПОДТВЕРЖДЁН (F092/F093)
- 12 бит-флипов в секции данных `beta.nra` (`corr12.nra`) → `check-beta` exit 0 «100% healthy», `verify-beta` exit 0 «2 chunk hashes OK». CRC/BLAKE3 чанков фактически не проверяются на этих путях. Один флип в другом прогоне тоже не пойман. Локации: `nra/nra-cli/src/main.rs:554-562,856-865,920-936`.
- Отдельно: `unpack` v1-архива с BETA-манифестом печатает `Error: Unknown manifest format…`, но **exit 0** (тот же класс «exit 0 при ошибке»).

### P1-16 DDP ZeroDivision — ПОДТВЕРЖДЁН (F071)
- Живой прогон против `nra_datasets.pytorch_ddp.NRADistributedSampler` (dataset из 1 элемента, `num_replicas=4`, `shuffle=False`): rank 0 → `[0]`, **ранги 1–3 → `ZeroDivisionError: division by zero`**. Локация: `nra/nra-python/nra_datasets/pytorch_ddp.py:111-116` (`math.ceil(padding_needed / len(indices))` при пустом шардe).

### Прочие наблюдения
- **Python 3.14 несовместим с pyo3 0.22.6** (`error: the configured Python interpreter version (3.14) is newer than PyO3's maximum supported version (3.13)`) — воспроизведено на `maturin develop` и `cargo clippy -p nra-python`. Базлайн возможен только с `PYO3_PYTHON` на 3.13. Для релиза это аргумент в пользу P1-01 (abi3-py39 + фикс матрицы).
- **F093 уточнение:** вывод `verify-beta` «valid binary BLAKE3» относится к хэшам чанк-таблицы манифеста, а не к содержимому блоков — 12 флипов в данных не меняют чанк-таблицу, поэтому «2 hashes OK». Гипотеза плана подтверждена.

## 4. Итог по P0/P1 (debug-вердикты)

| Пункт | Вердикт | Метод |
|---|---|---|
| P0-01 | **confirmed (live)** | evil.tar/zip → запись вне output |
| P0-02 | **confirmed (redacted)** | -G/-c grep по истории; remote чист |
| P0-03 | **confirmed (unchanged)** | fmt/clippy/tests зелёные только в рабочем дереве; limits.rs untracked |
| P0-04 | confirmed по статике | remote workflow не читались (read-only limit); правило «не пушить теги» критично |
| P0-05 | **confirmed (live)** | exit 101, panic beta_reader.rs:315 |
| P0-06 | **confirmed** (F004 live RSS 1.14 GiB; F002 — путь через manifest(), не CLI) | crafted fixtures |
| P0-07 | **confirmed (live)** | 0-байтовый файл, symlink-петля 64 файла, потеря sub/c.txt, перезапись дубля |
| P0-08 | platform-unavailable | нет windows-таргета; статика POSIX-вызовов не опровергнута |
| P0-09 | confirmed (static) | `as u32` без try_from в beta_writer.rs |
| P1-08/09 | **confirmed (live)** | 12 флипов → exit 0 |
| P1-16 | **confirmed (live)** | ZeroDivisionError на рангах 1–3 |

Coverage: из 9 P0 подтверждено живьём 5, redacted-проверкой 2 (P0-02, P0-03), статикой 1 (P0-09), недоступен 1 (P0-08). Из приоритетных P1 подтверждены P1-08/09 и P1-16; P1-17..19 (cloud) не воспроизводились без сети — вне скоупа debug-этапа.

## 5. Рекомендуемые пакеты исправлений (раздельно, каждый с регресс-тестами)

**Пакет code-1 «CLI-безопасность» (P0-01 + P0-07, M):**
1. `safe_relative_path` в nra-core (только `Component::Normal`, отклонять Prefix/RootDir/ParentDir/CurDir/NUL/`\`); вызов в `converter.rs:73,102`, `BetaWriter::add_*`, отклонение id при парсинге манифеста.
2. `unpack/unpack-beta` → общий `extract_all` с `canonicalize(parent).starts_with(canonicalize(output))` и `create_new`.
3. `unwrap_or_default` → `Result` с путём в сообщении (`main.rs:433,770`); walkdir `follow_links(false)`; append рекурсивный со `strip_prefix`; политика дублей `InvalidInput`/`--replace`.
4. Регресс-тесты `nra-cli/tests`: evil.tar/zip, chmod 000, symlink-петля, append-подкаталоги, дубль id.

**Пакет code-2 «Парсер D6» (P0-05 + P0-06, M):**
1. Полная валидирующая десериализация в `open()`; `manifest()` → `io::Result`; удалить `expect` (`beta_reader.rs:528-541,605-607`).
2. Хелпер `mmap_slice(offset,len)` с `checked_add`+`get` для всех срезов (`beta_reader.rs:315,1164-1185,2046-2053`; `recovery.rs:196-199`; `format.rs:44-50`).
3. `to_flat_manifest` → `io::Result` с `min(total_files, varint_data.len())` + `try_reserve`; zstd-манифест потоково с `.take(MAX+1)`; LZ4: префикс до аллокации; единые лимиты из `limits.rs` (удалить локальные `MAX_DECOMPRESSED`).
4. Фикстуры из этого отчёта (`f000_panic.nra`, `f002_oom.nra`, `f004_bomb.nra`) в `nra-core/tests/fixtures/malformed/` + DoD-тесты по RSS.

**Пакет code-3 «Запись и целостность» (P0-09 + P1-08, S–M):** `u32::try_from` в beta_writer; BLAKE3-пересчёт блоков в verify-beta; exit-коды 0/1/2/3; тест на бит-флип.

**Пакет devops-1 «Секрет и история» (P0-02, GATED-шаги владельца):** отзыв токена → backup bundle → filter-repo → gitleaks; до этого запрет push тегов v2.5.0/v2.6.0.

**Пакет devops-2 «Сборка/CI» (P0-03 + P0-08, S):** закоммитить рабочее дерево логическими коммитами (build.rs fix уже сделан локально); `rustup target add x86_64-pc-windows-msvc` + `cargo check -p nra-core --target …` локально; `#[cfg(unix)]` для shm_cache; матрица windows/macos в ci.yml.

**Пакет algo-1 «DDP-сэмплер» (P1-16, S):** паддинг по схеме `DistributedSampler` (глобальная перестановка → pad → срез), валидация `world_size>0`; `shard` → `PyResult` с `ValueError`.

**Пакет architect-консультация:** PyO3 0.22.6 vs Python 3.14 (решение: abi3-py39 или апгрейд pyo3) — входит в P1-01.

## 6. Внешние owner-only шаги

1. Отзыв/ротация HF-токена (huggingface.co/settings/tokens) — только владелец.
2. Решение о `git filter-repo` и push — GATED.
3. Установка windows-таргета или CI-матрица для подтверждения/опровержения P0-08 живой сборкой.
4. Read-only проверка origin-workflow (F119) через GitHub UI — не выполнялась в этой сессии (лимит на сетевые мутации соблюдён).
