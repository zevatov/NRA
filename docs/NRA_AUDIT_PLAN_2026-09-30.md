# NRA: сводный аудит и приоритизированный план улучшений

- **Дата аудита:** 2026-09-30. Документ сведён 2026-10-01.
- **Объект:** репозиторий `nra/` (workspace 2.7.0, HEAD `63cb53a` «Release v2.6.0», рабочее дерево не закоммичено), GitHub `zevatov/NRA`, PyPI `nra`, HF `zevatov/*`.
- **Охват:** 8 областей: core-format-arch, security-crypto, cloud-perf, python-build-tests, cli-server-tools, ci-release-github, docs-truth, strategy-market. Всего 177 находок (F000–F176).
- **Проверка:** находки уровня critical и high прошли независимую верификацию. Medium и low независимо не проверялись, кроме тех, что указаны в поле verdict (см. Приложение B).
- **Правило исполнения:** шаги с пометкой **[GATED]** (push, tag, PyPI, HF, отзыв токена, переписывание истории, настройки GitHub, crates.io) выполняются только после явного «да» владельца.
- **Обозначения:** `path:line` даны относительно корня репозитория `nra/`. `F###` — ID находки из Приложения A.

---

## 1. TL;DR

- **Секрет в истории.** HF-токен лежит открытым текстом в локальных коммитах `63cb53a` (тег v2.6.0) и `cdeae38` (тег v2.5.0). На origin его пока нет: там только `main=5352ee0`, `dev=65e69a4` и теги v1.0.2/v1.0.3. Любой push main (впереди на 66 коммитов) или `git push --tags` опубликует токен. Сначала отзыв, потом чистка истории (F113, F032).
- **Zip-slip подтверждён на практике.** `convert` сохраняет пути `../x` и `/abs/x`, а `unpack-beta`, `unpack` и GUI пишут через `output.join(file_id)` за пределы целевого каталога (F089, F028, F109).
- **Обещание ADR Phase 0 D6 («malformed → InvalidData, never panic/OOM») не выполнено.** Паника `beta_reader.rs:315` воспроизведена на 80-байтном архиве. Кроме того: `expect` в ленивом `manifest()`, OOM через varint `total_files`, zstd-бомба в манифесте `NRA\x02`, LZ4 size-prefix. Лимиты в `limits.rs` и `codec.rs` разъехались в 8 раз (F000–F005, F013, F042).
- **Тихая потеря данных при упаковке.** `fs::read(..).unwrap_or_default()` сохраняет нечитаемые файлы пустыми с exit 0. `pack` ходит по symlink (попадают /etc/hosts и петли). `append` теряет подкаталоги и плодит дубли id. Writer молча усекает размеры до u32 (F091, F090, F095, F008, F009).
- **Сборка.** Закоммиченный HEAD красный в CI: clippy на `nra-core/build.rs:12`. Сборка под Windows почти наверняка сломана, потому что `shm_cache`/`gpu_direct` вызывают POSIX без `cfg(unix)`. Кросс-платформенный CI последний раз запускался 2026-05-01 (F070, F061).
- **На origin лежат старые workflow без гейтов.** Publish срабатывает на любой тег `v*`. Новые гейты (`ci` + `NRA_PUBLISH`) существуют только локально и не закоммичены (F119).
- **Упаковка.** Wheels собираются только под cp310 без abi3, хотя заявлено `requires-python >=3.8`. На PyPI есть только 1.0.2 с одним wheel (macOS arm64 cp313). Для большинства пользователей `pip install nra` означает сборку Rust из sdist (F069, F117, F118).
- **README не работает с первой строки.** `food-101.nra` отдаёт 404. `NRAMapDataset` не принимает URL и не имеет `filter_ext`. `cargo install nra-cli` возвращает 404 (F137, F138, F139).
- **README нарушает собственный канон** (HANDOFF 09-24: «FPS is not a KPI», «no comparable:true → no claim»). В нём FPS-таблицы, «10-40 sec», «150ms», «4-8x», «B+ Tree», ссылка на несуществующий отчёт и несправедливые таблицы сравнения без Lance/LitData/Xet (F140–F146, F159).
- **Шифрование не закрывает сценарий «недоверенное хранилище».** Манифест (имена, размеры, неключевые BLAKE3 открытого текста) не шифруется и не аутентифицирован (F161, F027).
- **Облачный egress.** Шардирование `step_by(world_size)` раздаёт каждый блок всем воркерам. Prefetch ставит в очередь всю эпоху поверх FIFO-кэша, отсюда кратный перерасход трафика (исторически 623.5 MB против 106.3 MB). Фиксы 2.5.2/2.6.0 корневую причину не устранили (F048, F051, F052).
- **Экспериментальные подсистемы** (GPU, eBPF, Poincaré, lensing, nra://, FUSE, MCP) компилируются безусловно. Часть из них фиктивна (cuda/gds — пустые фичи) или не собирается (ebpf), при этом в vision помечена «[x] Выполнено» (F059, F062, F162, F176).
- **Рынок.** 0 stars, 4 загрузки в месяц, последний push 2026-05-01. Каждое свойство NRA по отдельности уже есть у зрелых систем (Lance 2.2, HF Xet, LitData+Fernet, wids). Phase 2 не закрыта: `comparable: false`, конкуренты `skipped` (F163, F168).
- **Что работает.** Рабочее дерево зелёное: `cargo test` проходит (112 тестов в nra-core), `pytest` даёт 100 passed, maturin собирает wheel за 38 с. AES-256-GCM с AAD `NRA1||uuid||offset` корректен. У registry-server хорошая санитизация tar.

### Top-10 действий

1. **[GATED, владелец]** Отозвать HF-токен на huggingface.co/settings/tokens и выпустить fine-grained. До чистки истории ничего не пушить (P0-02, P0-04).
2. Ввести единую `safe_relative_path` в nra-core и применять её в writer, converter, unpack, GUI и FUSE. Добавить регресс-тесты evil.tar/evil.zip (P0-01).
3. Закоммитить рабочее дерево логическими пакетами и получить зелёный `clippy -D warnings` + `cargo test` на чистом checkout (P0-03).
4. Закрыть D6: все паники и OOM на malformed-входе должны превращаться в `InvalidData`. Единые лимиты, malformed-фикстуры, cargo-fuzz (P0-05, P0-06).
5. Убрать тихую потерю данных: `unwrap_or_default`, обход symlink, дубли id, усечение u32 (P0-07, P0-09).
6. Сменить `cfg` для `shm_cache`/`gpu_direct` на `cfg(unix)` и добавить `cargo check` на windows/macos в каждый PR (P0-08, P1-20).
7. **[GATED]** Одним проходом `git filter-repo`: токен → REDACTED, удалить `.fonts*/`. Затем push main с новыми workflow и зелёный CI (P0-02).
8. Wheels на `abi3-py39` с полной матрицей и smoke-тестом установки. PyPI Trusted Publishing (OIDC), environment с ручным approval (P1-01, P1-21).
9. Привести README к канону: рабочий quickstart на существующем датасете, убрать непроверенные цифры, фактологическая матрица с Lance/HF Xet/LitData/wids, раздел Limitations (P1-02, P1-03).
10. Перейти на шардирование по блокам и скользящее окно prefetch. Затем бенчмарк Phase 2 slice B с kill-criteria и решением к 2026-12-15 (P1-17, P1-18, P3-02, P3-03).

---

## 2. Идея и позиционирование

### 2.1 Суть

NRA (Neural Ready Archive) — это один самодостаточный файл с гетерогенными сэмплами. Внутри архива работает CDC-дедупликация (FastCDC). Данные лежат в solid-блоках zstd/lz4, каждый блок шифруется AES-256-GCM с AAD, привязанной к позиции. Индекс держится в манифесте (HashMap или бинарный поиск после загрузки). Чтение идёт через HTTP Range с любого S3/CDN без сервера. Техническая новизна состоит только в сочетании этих свойств: по отдельности каждое уже закрыто зрелыми конкурентами (F160, вердикт unverifiable, внешние источники не перепроверены).

### 2.2 Честное сравнение (состояние на 2026-09)

Обозначения: Y — есть, P — частично, N — нет. Внешние утверждения взяты из области strategy-market и не перепроверялись независимо (F160 unverifiable, F159 partially).

| Система | Гетерогенные файлы | Random access по ключу | HTTP / object store | CDC-дедупликация | Шифрование | Зрелость |
|---|---|---|---|---|---|---|
| **NRA 2.7.0** (не опубликован) | Y | Y (манифест; HashMap/binary search, **не** B+ Tree) | P (HTTP Range; нет s3/gcs SDK) | Y (внутри архива) | P (AES-GCM на блок; **манифест открыт и не аутентифицирован**) | 0 stars, PyPI 1.0.2, 4 загрузки/мес |
| WebDataset + wids | Y (tar) | P (wids: индекс/mmap) | Y | N | N | де-факто стандарт |
| MosaicML Streaming (MDS) | P | Y | Y (s3/gcs/azure/oci) | N | N | Databricks |
| LitData | P | Y | Y (s3/gcs/azure) | N | Y (Fernet sample/chunk) | активные релизы 2026 |
| FFCV | P | Y (локально) | N | N | N | стагнирует |
| Lance 2.2 | Y (Blob V2) | Y | Y (object_store) | N (версионирование) | N (на уровне хранилища) | на HF Hub с 02.2026 |
| HF Datasets + Xet | P | P | Y | Y (CDC ~64KB, по всему хранилищу) | N (приватные репо) | 21 PB, стриминг до 100x быстрее |
| ArrayRecord + Grain | P | Y | P (GCS) | N | N | Google/JAX |
| Zarr v3 sharding | N (массивы) | Y | Y | N | N | научные данные |
| zstd seekable | N | Y (seek table) | Y (Range) | N | N | 9+ реализаций |
| NVIDIA DALI | пайплайн, не формат | — | P | — | — | партнёр, не конкурент |
| Deep Lake | Y (тензоры) | Y | Y | N | N | ушёл в AI-БД |

Исторические слабости NRA (ПЛАН_v2x.md:544–548, HANDOFF 09-24:63–66) касаются замеров v2.5.1 и не перемерялись (F165 partially):
- холодный манифест 30–150 с, до 357 с на Imagenette, против 2–3 с у WebDataset;
- egress при global shuffle: 623.5 MB против 106.3 MB на CIFAR-10;
- около 6.5 GB избыточного трафика на Imagenette;
- на локальной RTX 5090 NRA медленнее WebDataset.

### 2.3 Клин (wedge use-case)

**Сценарий: «шифрованные гетерогенные multimodal-датасеты в чужом или недоверенном object storage с выборочным чтением по ключу и оплатой только прочитанных байтов».**

- **Целевые пользователи.** Data vendors и команды, которые раздают приватные или лицензированные корпуса (медицина, автопилоты, речь) партнёрам или размещают их в чужом облаке. Это ML-инженеры средних команд без кластера Databricks или LanceDB.
- **Точки, где комбинация может выиграть:**
  1. sparse random access (1% сэмплов по ключу) из одного зашифрованного файла на CDN/S3;
  2. доставка новой версии датасета (delta) с дедупликацией внутри архива. Это оценивается метрикой «bytes uploaded per version».
- **Предусловия, без которых клин несостоятелен:**
  - шифрование и аутентификация манифеста, keyed-хэши чанков (P1-06);
  - нативный `object_store` (s3/gcs/azure) и fsspec (P3-04);
  - отсутствие over-fetch при global shuffle, либо честно канонизированный block-window (P1-17, P2-06);
  - холодный старт ≤ 5 с на 10 GB (P2-05).

### 2.4 Kill criteria (предлагается зафиксировать в ROADMAP, F174)

Контрольная дата — **2026-12-15**. На бенчмарке Phase 2 slice B (P3-02) NRA должен выполнить хотя бы один пункт:

1. На sparse-access или version-update сценарии egress в USD на ≥30% ниже, чем у лучшего из Lance 2.2, LitData(+Fernet) и wids.
2. Отставание по steps/s end-to-end не больше 10% от лучшего конкурента.
3. TTFB (время до первого сэмпла, включая манифест) ≤ 5 с на 10 GB в S3/R2.
4. Есть не меньше 1 внешнего пилотного пользователя.

Если пункты 1 и 3 провалены и пилотов нет, NRA замораживается как исследовательский прототип:
- README получает статус «research prototype»;
- как backend рекомендуются Lance или LitData;
- репозиторий архивируется **[GATED]**.

---

## 3. Карта состояния

| Область | Состояние | Главные риски | Оценка 1–5 |
|---|---|---|---|
| Формат и ядро (nra-core) | Строгий `read_file` (D2), блок encrypted delta (D3), SHM off (D4) и лимиты в limits.rs сделаны. D6 не выполнен. `beta_reader.rs` на 3023 строки. Параллельно живут legacy и Beta* стеки. | Паники и OOM на malformed-входе; неатомарная запись; усечение u32; UB под ebpf | 2 |
| Безопасность и криптография | AES-GCM + AAD корректен, у registry-server хорошая санитизация tar, SHM 0o600 | Zip-slip; HF-токен в истории; манифест открыт и не аутентифицирован; MCP пишет куда угодно; секрет GUI в коде; гонки SHM | 2 |
| Облако и производительность | block_window, адаптивный блок и дедупликация prefetch частично помогают | Шардирование раздаёт блоки всем воркерам; prefetch на всю эпоху поверх FIFO-кэша; манифест N+1; нет ETag и нормального retry | 2 |
| Python-пакет | 100 тестов проходят, pickle и DataLoader(num_workers) работают | Только cp310 без abi3; ошибки превращаются в KeyError; fallback не читает Rust-архивы; ZeroDivision в DDP-сэмплере | 3 |
| CLI, сервер, инструменты | Команды из README существуют | Zip-slip; тихие пустые файлы; exit 0 при ошибках; verify-beta без BLAKE3; 0 тестов; некорректный bench_tool | 2 |
| CI и релизы | Локально есть новые гейты и полная матрица publish | HEAD красный; на origin старые workflow; Windows сломан; нет OIDC, SHA-пиннинга, dependabot, cargo-deny, MSRV, branch protection | 1 |
| Документация | Честные баннеры статуса в README; есть ADR, HANDOFF и ROADMAP | Нерабочий quickstart; запрещённые каноном цифры; спецификация формата не соответствует коду; 438 битых ссылок; 31 файл без индекса | 2 |
| Стратегия и рынок | North Star в ROADMAP сужен правильно | Нет доказанного преимущества; scope creep; нулевая тяга; конфликт имени .nra (Nero) | 2 |
| Тесты | cargo test и pytest зелёные в рабочем дереве | Нет malformed/fuzz; у CLI и сервера 0 тестов; 10 тестов вне CI (4 падают); только Linux | 2 |

---

## 4. План по приоритетам

Критерии приоритета:
- **P0:** безопасность, целостность данных, утечки, сломанная сборка. Выполняется до любого push.
- **P1:** обязательно до релиза 2.7.0.
- **P2:** качество, производительность, DX.
- **P3:** стратегия.

Трудоёмкость: S — до 1 дня, M — 2–4 дня, L — 1–2 недели, XL — больше 2 недель.

### P0 — безопасность, целостность, утечки, сломанная сборка

#### P0-01. Zip-slip: пути `../` и абсолютные при convert, unpack и распаковке в GUI
- **Находки:** F089 (critical, confirmed), F028 (high, confirmed), F109 (GUI-часть, partially).
- **Область:** cli, core, gui.
- **Проблема:** `nra-cli/src/converter.rs:73` (`entry.path()?.to_string_lossy()`) и `:102` (`entry.name()` без `enclosed_name`) сохраняют пути из tar/zip без проверки. Распаковка идёт через `output.join(file_id)` в `nra-cli/src/main.rs:672` (unpack-beta, с `create_dir_all`), `main.rs:308` (unpack v1) и `nra-gui/src/main.rs:615`. В ядре есть только проверка длины (`beta_reader.rs:274-279`, `:317-322`). Воспроизведено в `/tmp/nra-audit/cli`: из `evil.tar` и `evil.zip` получены `out/escape_tar.txt` и `/tmp/nra-audit/cli/abs_tar.txt`.
- **Влияние:** скачанный датасет перезаписывает `~/.ssh/authorized_keys`, `~/.bashrc` и т.п., вплоть до RCE. Для инструмента, работающего с чужими датасетами HF/S3, это основной вектор атаки.
- **Шаги:**
  1. Добавить в nra-core `pub fn safe_relative_path(id: &str) -> io::Result<PathBuf>`. Разрешён только `Component::Normal`. Отклонять RootDir, Prefix, ParentDir, CurDir, NUL, `\`, пустые сегменты. Перенести сюда логику `sanitize_entry_path` из registry-server.
  2. Вызывать её в `BetaWriter::add_*`/`add_prechunked` и в converter (для zip через `enclosed_name()`). В reader отклонять такие id при парсинге манифеста (InvalidData).
  3. Все распаковки (CLI unpack/unpack-beta, GUI, FUSE lookup, Python extract) свести в общий `extract_all(reader, output)`. После `create_dir_all` сверять `canonicalize(parent).starts_with(canonicalize(output))`, открывать файлы с `create_new`/`O_NOFOLLOW`.
  4. Регресс-тесты: evil.tar, evil.zip, абсолютный id, `..`, symlink, заранее подложенный в output.
- **DoD:** на всех трёх фикстурах convert и unpack возвращают ошибку, ничего не пишется вне output. Тесты в CI. Архив с `..`-id не проходит `BetaReader::open`.
- **Трудоёмкость:** M. **Зависимости:** нет. Блокирует P1-09.

#### P0-02. HF-токен в локальной истории и 193 МБ мусора: отзыв и чистка до push [GATED]
- **Находки:** F113 (critical, partially), F032 (medium, partially), F114 (medium, confirmed), F129 (часть: внутренняя записка в SECURITY.md).
- **Область:** ci-release, security.
- **Проблема:**
  - Литерал `hf_R…` (37 символов) лежит в `scratch/{benchmark_v2,create_mixed_dataset,dryrun_v2,test_hf_stream,upload_to_hf}.py` в коммитах `63cb53a` (тег v2.6.0, HEAD) и `cdeae38` (тег v2.5.0). По F032 проверено: `git merge-base --is-ancestor` для origin main и dev возвращает 1, то есть на remote токена нет. В рабочем дереве литерала нет.
  - `.fonts/` (96 файлов) и `.fonts_clean/` (32 файла), всего около 193 МБ, добавлены в `b24f17b`, которого нет на origin.
  - `SECURITY.md:3-5` называет точный коммит и файлы с секретом.
- **Влияние:** первый же push main или тегов публикует действующий токен с правом записи в `zevatov/*`. Репозиторий навсегда вырастет примерно с 105 до 250+ МБ.
- **Шаги:**
  1. **[GATED, владелец]** Отозвать токен и выпустить fine-grained токен только на нужные датасеты. Обновить секрет `HF_TOKEN` в GitHub.
  2. Сделать бэкап: `git bundle create ../nra-backup.bundle --all`.
  3. **[GATED]** Одним проходом выполнить `git filter-repo --replace-text <(echo 'hf_…==>REDACTED') --path .fonts --path .fonts_clean --path-glob 'test_theme.*' --invert-paths` (точный набор путей согласовать).
  4. Убрать записку владельца из SECURITY.md (перенести в `.private/`) до коммита SECURITY.md.
  5. Добавить в `.gitignore` `.fonts*/`, `/scratch/`, `.env*`, `*.cast`.
  6. Подключить pre-commit gitleaks и job gitleaks в CI.
  7. Проверить утечки вне git: копии `scratch/`, логи sync_hf.yml.
- **DoD:** `git log --all -G 'hf_[A-Za-z0-9]{30,}'` пуст. `git count-objects -vH` показывает size-pack меньше 60 МБ. gitleaks в CI зелёный. Токен отозван (подтверждает владелец).
- **Трудоёмкость:** M. **Зависимости:** P0-03 (коммиты рабочего дерева до переписывания истории), P0-04.

#### P0-03. Закоммиченный HEAD не проходит CI, рабочее дерево не закоммичено
- **Находки:** F070 (high, confirmed), F088 (info).
- **Область:** ci-release, build.
- **Проблема:** в `git show HEAD:nra-core/build.rs:12` стоит `.args(&[`, и clippy `-D warnings` падает (`/tmp/nra-audit/head-clippy.txt`, `.github/workflows/ci.yml:40`). В рабочем дереве уже `.args([`, а вместе с ним около 97 изменённых файлов, включая nra-python и workflow. Рабочее дерево зелёное: `cargo test` ok, `pytest` 100 passed, wheel собирается.
- **Влияние:** любой push или PR даёт красный CI. Тег 2.7.0 поставить нельзя. Рабочее состояние существует только локально.
- **Шаги:**
  1. Разбить изменения на логические коммиты: build.rs fix, workflow-гейты, nra-python, тесты, docs.
  2. На чистом checkout (`git worktree add /tmp/nra-clean HEAD`) прогнать `cargo fmt --check`, `cargo clippy --workspace --exclude nra-python --all-targets -D warnings`, `cargo test --workspace`, `pytest -q nra-python/tests bench/harvest/tests`.
- **DoD:** все четыре команды зелёные на чистом checkout HEAD. `git status` чистый.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P0-04. На origin старые workflow без гейтов: публикация на любой тег `v*`
- **Находки:** F119 (medium, confirmed; в процессе релиза это блокер).
- **Область:** ci-release.
- **Проблема:** на origin в `publish.yml` стоит `if: startsWith(github.ref,'refs/tags/')` и `needs: [linux, musllinux, windows, macos, sdist]`, без `ci` и без `NRA_PUBLISH`. В `ci.yml:35,39` fmt/clippy помечены `continue-on-error: true`. У `release.yml` `contents: write`. Секреты `PYPI_API_TOKEN` и `HF_TOKEN` заданы. Локально лежат 9 тегов v2.x.
- **Влияние:** `git push --tags` загрузит на PyPI непроверенные сборки и перезапишет README HF-датасетов. GitHub запускает workflow из коммита тега, поэтому теги на старых коммитах сработают по старой схеме.
- **Шаги:**
  1. Зафиксировать правило «никаких push тегов до завершения P0-02 и P1-21».
  2. **[GATED]** Решить судьбу локальных тегов v2.0.0–v2.6.0: удалить или оставить только локально. Не пушить их ни при каких условиях: v2.5.0 и v2.6.0 содержат токен.
  3. Переменную `vars.NRA_PUBLISH` не задавать до готовности к релизу.
- **DoD:** на origin работают новые workflow с гейтом `ci` + `NRA_PUBLISH`. Локальные теги v2.x удалены или задокументированы как internal.
- **Трудоёмкость:** S. **Зависимости:** P0-02.

#### P0-05. D6: паники на malformed-архиве
- **Находки:** F000 (medium, confirmed, воспроизведено), F001 (medium, confirmed), F005, F042, F014 (часть с from_bytes), F015 (часть с unwrap).
- **Область:** core-format.
- **Проблема:**
  - `beta_reader.rs:300-315`: `&manifest_buf[string_table_start..]` без проверки `<= len`. Для v5 `header_offset=8256`, и `nra-cli info-beta` на `/tmp/nra-audit/v5_short.nra` падает с «range start index 8320 out of range for slice of length 48».
  - `beta_reader.rs:528-541` и `:605-607`: `expect` в ленивом `manifest()`, при этом `open()` не делает полную десериализацию.
  - `beta_reader.rs:1164-1185` и `:2046-2053`: `block_offset as usize + compressed_size` без checked_add.
  - `recovery.rs:196-199`: `start + original_size` без проверки.
  - `format.rs:44-50`: `from_bytes` не проверяет `manifest_offset + manifest_size`.
  - `manifest.rs:805-937`: `try_into().unwrap()`, который ADR D6 (строка 162) требовал убрать.
- **Влияние:** любой подделанный или обрезанный .nra роняет CLI и registry-server, а в Python выбрасывает `PanicException` (наследник `BaseException`, `except Exception` его не ловит). Это прямое нарушение ADR Phase 0 D6.
- **Шаги:**
  1. В `open()` выполнять полную валидирующую десериализацию через `FlatManifest::deserialize`/`VarintManifest::deserialize` и хранить результат. `manifest()` должен возвращать `io::Result<&BetaManifest>`, `expect` удалить.
  2. Ввести хелпер `mmap_slice(offset: u64, len: usize) -> io::Result<&[u8]>` (try_from + checked_add + `get`) и использовать его во всех четырёх путях чтения блока и в recovery.
  3. В `from_bytes`: `checked_add(manifest_offset, manifest_size)`.
  4. В `manifest.rs` заменить `try_into().unwrap()` на `limits::read_*`. Полный рефакторинг — в P2-03.
  5. Malformed-фикстуры в `nra-core/tests/fixtures/malformed/`: обрезанный v5, огромный records_size, block_offset около u64::MAX, битый varint. Добавить cargo-fuzz таргет на `BetaReader::open` + `read_file`.
- **DoD:** все фикстуры возвращают `ErrorKind::InvalidData`. fuzz 10 минут без паник в CI (nightly или cron). `grep -n 'expect(\|unwrap()' nra-core/src/{beta_reader,manifest,varint_manifest,format}.rs` не находит ничего вне тестов.
- **Трудоёмкость:** M. **Зависимости:** нет. Связано с P0-06 и P2-03.

#### P0-06. D6: OOM и декомпрессионные бомбы, расхождение лимитов
- **Находки:** F002 (high, confirmed), F004 (high, confirmed), F003 (medium, partially), F013 (medium).
- **Область:** core-format, security.
- **Проблема:**
  - `varint_manifest.rs:169` делает `Vec::with_capacity(total_files as usize)` при непроверенном `total_files` (`:252`). При `u32::MAX` это около 280 ГБ, аварийное завершение процесса, включая Python. На `:173-177` `else { break; }` молча обрезает записи.
  - `manifest.rs:264-274`: `zstd::decode_all` без ограничения распакованного размера, 64 МиБ сжатых данных превращаются в десятки ГБ.
  - `codec.rs:291-307`: `lz4_flex::decompress_size_prepended` выделяет память до проверки лимита. По F003 реальный RSS ограничивает ленивый calloc, но проверка всё равно идёт в неправильном порядке.
  - `limits.rs:13` задаёт `MAX_UNCOMPRESSED_BLOCK = 64 МиБ`, а в `codec.rs:241` и `compression.rs:10` стоит `MAX_DECOMPRESSED = 512 МиБ`. Реальный потолок в 8 раз выше заявленного.
- **Влияние:** OOM или abort при открытии архива в `BetaReader::open`, `NraReader` и registry. Лимиты ADR D6 обходятся.
- **Шаги:**
  1. `total_files = min(total_files, varint_data.len())` и `try_reserve`. При ошибке записи возвращать `Err`. Сигнатура `to_flat_manifest -> io::Result`.
  2. Манифест распаковывать потоково через `zstd::Decoder` + `.take(MAX_MANIFEST_DECOMPRESSED + 1)`, лимит вынести в `limits.rs`.
  3. LZ4: сначала прочитать префикс u32, сравнить с `MAX_UNCOMPRESSED_BLOCK`, затем `lz4_flex::block::decompress_into`.
  4. Удалить локальные `MAX_DECOMPRESSED` и передавать `max_out` в `codec::decompress`.
  5. Добавить regression-тест на каждый пункт D6.
- **DoD:** тесты с `total_files=u32::MAX`, zstd-бомбой в манифесте и LZ4-префиксом `0xFFFFFFFF` возвращают InvalidData при пиковом RSS меньше 100 МБ. В `nra-core/src` один источник лимитов.
- **Трудоёмкость:** M. **Зависимости:** P0-05.

#### P0-07. Тихая потеря и утечка данных при упаковке: пустые файлы, обход symlink, append, дубли id
- **Находки:** F091 (high, confirmed), F090 (medium, confirmed), F043 (low), F095 (medium), F008 (medium).
- **Область:** cli, core.
- **Проблема:**
  - `nra-cli/src/main.rs:433` и `:770`: `fs::read(path).unwrap_or_default()`. Проверено: файл с `chmod 000` попадает в архив с размером 0, exit 0.
  - `main.rs:222-242`: `is_dir()`/`is_file()` следуют по symlink. Петля `sub/loop -> ..` дала 130 файлов, `/etc/hosts` попал в архив.
  - `main.rs:765-774`: append обходит только верхний уровень, id берётся из `file_name().unwrap()`. `sub/new.txt` потерян, `a.txt` в манифесте дважды.
  - `delta.rs:203-212` не проверяет дубли id: бинарный поиск и HashMap в ридере возвращают разные версии файла.
- **Влияние:** порченые сэмплы, которые проходят `verify-beta`. Приватные файлы утекают в публикуемый датасет. `read_file` становится неоднозначным.
- **Шаги:**
  1. Заменить `unwrap_or_default` на Result: `par_iter().map(..).collect::<Result<Vec<_>>>()`, путь в сообщении. Опционально флаг `--skip-unreadable` со счётчиком в stderr.
  2. Обход через `walkdir` с `follow_links(false)`. Symlink по умолчанию пропускать с предупреждением. `--follow-symlinks` защищать множеством посещённых `(dev, ino)`.
  3. append перевести на общий рекурсивный обход с относительными id (strip_prefix).
  4. Политика дублей в `delta_pack` и append: по умолчанию `InvalidInput`, флаг `--replace` удаляет старую запись. Проверять до записи.
- **DoD:** тесты `nra-cli/tests`: нечитаемый файл даёт exit ≠ 0, symlink-петля завершается, append с подкаталогами сохраняет всё, повторный append одного пути даёт ошибку.
- **Трудоёмкость:** M. **Зависимости:** P0-01 (общий обход и путь). Связано с P1-09.

#### P0-08. Сборка под Windows сломана: POSIX-вызовы без `cfg(unix)`
- **Находки:** F061 (high, confirmed).
- **Область:** build, ci.
- **Проблема:**
  - `nra-core/src/lib.rs:22-23` компилирует `shm_cache` на всех целях кроме wasm. `shm_cache.rs:102-151,193` вызывает `shm_open`, `fstat`, `geteuid`, `ftruncate`, `mmap`, `mode_t`, а в `libc-0.2.186/src/windows` этих функций нет.
  - `gpu_direct.rs:66-74` вызывает `posix_memalign` для всех не-linux-gds целей.
  - `publish.yml` требует `needs.windows.result=='success'`. Последний «Cross-Platform Build Test» был 2026-05-01, а `shm_cache` появился в `53cc832` 2026-05-28.
- **Влияние:** релиз 2.7.0 упадёт на job windows. Заявленная кросс-платформенность не проверялась с мая.
- **Шаги:**
  1. `#[cfg(unix)] pub mod shm_cache;`, для прочих платформ заглушка по образцу wasm (`lib.rs:26-93`).
  2. В `gpu_direct` для не-unix использовать `std::alloc::alloc(Layout)`.
  3. Локально: `rustup target add x86_64-pc-windows-msvc && cargo check -p nra-core --target x86_64-pc-windows-msvc`.
  4. Матрица windows/macos в ci.yml — в P1-20.
- **DoD:** `cargo check --workspace` зелёный на windows-latest в CI.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P0-09. Writer молча усекает размеры до u32
- **Находки:** F009 (medium).
- **Область:** core-format.
- **Проблема:** `beta_writer.rs:409-410` (`original_size as u32`, `inner_offset as u32`), `:434` (`stored_len(..) as u32`), `:510`, `manifest.rs:631` (`(records.len()*64) as u32`). Проверок `MAX_FILE_ORIGINAL`/`MAX_COMPRESSED_BLOCK` при записи нет.
- **Влияние:** файл ≥ 4 ГиБ (видео, веса) даёт корректный на вид, но битый архив. Ошибка всплывает только при чтении.
- **Шаги:**
  1. Заменить `as u32` на `u32::try_from(x).map_err(InvalidInput)?`.
  2. Для размеров, не помещающихся в u32, использовать MsgPack-манифест (u64) или явно отказывать.
  3. Лимиты `limits.rs` проверять при записи так же, как при чтении.
- **DoD:** тест с синтетическим `original_size > u32::MAX` (без реального файла, через `add_prechunked`) даёт ошибку записи. `grep 'as u32'` в writer пуст.
- **Трудоёмкость:** S. **Зависимости:** нет.

### P1 — до релиза 2.7.0

#### P1-01. Wheels: abi3, полная матрица Python, полный набор на PyPI
- **Находки:** F069 (high, confirmed), F118 (high, confirmed), F117 (high, confirmed).
- **Область:** python, ci-release.
- **Проблема:**
  - `publish.yml:36,56,75` собирает с `-i python3.10`/`-i python`. В `nra-python/Cargo.toml:14` только `extension-module`, без abi3. `pyproject.toml:12` объявляет `requires-python >=3.8`. Все 9 `python-version` равны `'3.10'`.
  - По F118 на origin стояло `--find-interpreter`, то есть локальный HEAD здесь регрессировал.
  - На PyPI только 1.0.2: `nra-1.0.2-cp313-cp313-macosx_11_0_arm64.whl` и sdist.
- **Влияние:** `pip install nra` на Linux, Windows, Intel Mac и любом Python кроме одного требует Rust-тулчейна. Для Colab и серверов пакет фактически не устанавливается.
- **Шаги:**
  1. `pyo3 = { workspace = true, features = ["extension-module", "abi3-py39"] }`. `requires-python >=3.9` (3.8 EOL). Отдельно `cp313t` для free-threaded, если заявляется.
  2. Удалить `PYO3_USE_ABI3_FORWARD_COMPATIBILITY`.
  3. Добавить job, который считает ожидаемое число файлов в `dist/` до upload.
  4. Smoke-тест: `pip install dist/*.whl && python -c 'import nra, nra_datasets'` на 3.9, 3.12, 3.13 и нативном aarch64.
  5. **[GATED]** Решить судьбу 1.0.3 (yank или запись в CHANGELOG).
- **DoD:** dry-run publish (workflow_dispatch без upload) даёт abi3-wheels для linux x86_64/aarch64, macOS universal2, windows x64 и sdist. Smoke проходит на 3 версиях.
- **Трудоёмкость:** M. **Зависимости:** P0-03, P0-08, P1-20.

#### P1-02. README: установка и quickstart не работают
- **Находки:** F137 (high, confirmed), F116 (medium, partially), F138 (high, confirmed), F139 (medium, confirmed), F102 (medium), F157 (medium, low confidence).
- **Область:** docs.
- **Проблема:**
  - `README.md:24,152,224`, `README_RU.md:140` и `docs/HF_README_NRA_BENCHMARKS.md:33,63,85` ссылаются на `food-101.nra`. Повторная проверка даёт 404: в siblings `nra-benchmarks` его нет, в `nra-food101` только README.
  - `README.md:148-152`: `NRAMapDataset(url, filter_ext=...)`. `filter_ext` нет в сигнатуре, поэтому TypeError. Затем `os.path.exists` (`pytorch.py:153-156`) даёт FileNotFoundError. Для URL нужен `NRACloudDataset` (`pytorch.py:630`) или универсальный класс (`:918`).
  - `README.md:252` и `README_RU.md:217` предлагают `cargo install nra-cli`, но на crates.io такого крейта нет.
  - В PyPI 1.0.2, вероятно, нет `nra_datasets.pytorch` (F157, требует проверки).
- **Влияние:** первые три примера падают у любого нового пользователя. Доверие теряется на первой минуте.
- **Шаги:**
  1. Переписать примеры на существующий файл (`pokemon.nra`/`wikitext.nra`/`nra-cifar10`) и правильные классы. Либо **[GATED]** перезалить `food-101.nra`.
  2. Установка CLI: `cargo install --git https://github.com/zevatov/NRA nra-cli` или бинарники Releases.
  3. Проверить `pip install nra==1.0.2 && python -c 'import nra_datasets.pytorch'`. Если импорт падает, разделить Quickstart на «PyPI stable» и «из исходников» до выхода 2.7.0.
  4. CI: smoke-тест, который выполняет блоки кода README на локальном фикстурном архиве, и cron link-check HEAD-запросами по всем URL `.nra`.
- **DoD:** все блоки кода README исполняются в CI. link-check зелёный. EN и RU исправлены.
- **Трудоёмкость:** S. **Зависимости:** P1-01 (формулировка установки).

#### P1-03. README и HF-карточки: непроверенные цифры и несправедливые сравнения
- **Находки:** F140, F141, F143 (medium, confirmed), F142 (medium, partially), F144, F145, F146, F156 (low), F158 (info), F159 (medium, partially).
- **Область:** docs, strategy.
- **Проблема:**
  - FPS-таблицы (`README.md:97-102`, `README_RU.md:83-88`) противоречат HANDOFF 09-24:54-55.
  - «10-40 sec» (`README.md:40`) противоречит 30–150 с (до 357 с) по HANDOFF:64. EN и RU расходятся: «~7 min» против «~30 минут».
  - «B+ Tree» (`README.md:42,54,189,261`, RU:24,186,228) — grep пуст. Часть про O(1) верна для HashMap (F142 partially).
  - «verified in the official benchmark report» (`README.md:86`) ведёт на методичку. Файла `NRA_Benchmark_v2_2026_06_18_v2.6.0.md` нет, якорь `#L385-L393` выходит за конец файла (186 строк).
  - «3.3 s против 38 s» (`README.md:46-54`) без артефактов. «150ms», «4-8x», «80% less space» (`:25,38,239`).
  - Таблицы `README.md:34-40,60-66` ставят ❌ у HF для dedup и stream и «ZIP Weak» для шифрования. Lance, LitData и wids не упомянуты. `README_RU.md:48` называет NRA «единственным форматом».
  - Mermaid-диаграмма `README.md:182-195` противоречит сама себе: «4000-8000 → 4MB», «instantly», «Zero-Disk».
- **Влияние:** README нарушает собственный канон проекта и первым же компетентным читателем опровергается.
- **Шаги:**
  1. Удалить из README EN/RU разделы «Pure I/O Performance», упаковку, строку TTFB, dedup-цифры, «B+ Tree» (также в `nra-python/README.md:123` и whitepaper), радары и слово «единственный». Историю перенести в `docs/archive/` с баннером HISTORICAL.
  2. Заменить таблицы фактологической матрицей из раздела 2.2 со ссылками на документацию конкурентов.
  3. Добавить раздел Limitations: холодный манифест, over-fetch при global shuffle, открытый манифест у зашифрованных архивов, отсутствие s3/gcs SDK.
  4. Перерисовать диаграмму честно: Range на header+manifest → lookup → Range на блок → decrypt/decompress → кэш.
  5. Структура README (≤120 строк) — по F158.
- **DoD:** в README нет чисел без ссылки на `bench/harvest/artifacts/*` с `comparable:true`. `grep -i 'B+ Tree\|FPS\|150ms\|4-8x\|единственный'` по README*.md пуст.
- **Трудоёмкость:** M. **Зависимости:** P1-06 (формулировки про шифрование).

#### P1-04. Версии и статус релизов рассинхронизированы
- **Находки:** F132 (medium), F147 (medium), F126 (medium), F083 (часть про `__version__`).
- **Область:** ci-release, docs.
- **Проблема:**
  - `README.md:261-266` отмечает v2.0–v2.5 как «✅ Released», хотя на remote только v1.0.2/v1.0.3.
  - Бейдж `published-1.0.2` захардкожен (`README.md:8`).
  - В CHANGELOG смешанный формат (`[2.7.0]`/`[v2.6.0]`), нет 1.0.x и compare-ссылок.
  - Версия продублирована вручную: `Cargo.toml:14` и `nra_datasets/__init__.py:14`. У нативного `nra` нет `__version__`. Нет проверки «тег == версия».
- **Влияние:** пользователь не понимает, что реально выпущено. Возможна публикация не той версии, а `--skip-existing` это скроет.
- **Шаги:**
  1. Для v2.0–v2.6 в таблице писать «internal milestone (unpublished)». Удалить захардкоженный бейдж.
  2. Привести CHANGELOG к Keep a Changelog с compare-ссылками.
  3. В `nra-python/src/lib.rs`: `m.add("__version__", env!("CARGO_PKG_VERSION"))`. В `nra_datasets` брать версию через `importlib.metadata.version("nra")`.
  4. В первом job релиза проверять `${GITHUB_REF_NAME#v}` против `cargo metadata`.
- **DoD:** `python -c 'import nra; print(nra.__version__)'` выводит 2.7.0. Release workflow падает при несовпадении тега и версии.
- **Трудоёмкость:** S. **Зависимости:** P0-04.

#### P1-05. Нормативная спецификация формата вместо несуществующей
- **Находки:** F148 (high, confirmed), F172 (medium), F014 (low, семантика flags).
- **Область:** docs, core-format.
- **Проблема:**
  - `docs/specs/specification_v1.md:21-60` описывает 64-байтный заголовок `'N''R''A'+Version`, Bloom 8 KB и UUID. В коде (`format.rs:1-14`) `NRA\0`, `FORMAT_VERSION=3`, `HEADER_SIZE=32`.
  - `nra_manifest.fbs` нигде не используется, flatbuffers есть только в `Cargo.toml:22`.
  - AAD `NRA1||uuid||offset_le_u64` и флаг 0x200 в спецификации не описаны.
  - Поле `flags` (`format.rs:11,37`) задокументировано как «reserved», а используется как размер блока в КБ с усечением u16: 64 МиБ даёт 0.
  - Всего шесть magic-вариантов манифеста.
- **Влияние:** по «официальной» спецификации сторонний ридер не прочитает ни одного архива. Нет контракта совместимости.
- **Шаги:**
  1. Написать `docs/FORMAT_SPEC.md` (EN, нормативный): 32-байтный заголовок, порядок байт, раскладки манифестов V3–V6 (одна каноническая для записи, остальные read-only), framing блока (codec byte, nonce 12, tag 16, AAD), флаги (явная раскладка для block_size, например log2), лимиты парсера, правила совместимости, threat model (из P1-06).
  2. Test vectors: маленькие `.nra` в `nra-core/tests/fixtures/` с hex-дампом.
  3. `pure_python_reader.py` сделать эталонной второй реализацией, которая проходит test vectors в CI (см. P2-13).
  4. `specification_v1.md` и `.fbs` перенести в `docs/archive/`. Удалить зависимость flatbuffers, если она не используется.
  5. Запись flags: `u16::try_from`, а не усечение.
- **DoD:** Rust- и Python-ридеры проходят test vectors в CI. Документ описывает каждый байт заголовка и блока.
- **Трудоёмкость:** L. **Зависимости:** P0-05, P0-06.

#### P1-06. Манифест не шифруется и не аутентифицирован
- **Находки:** F161 (high, confirmed), F027 (medium, confirmed).
- **Область:** security-crypto, strategy.
- **Проблема:**
  - `beta_writer.rs:442-458` и `:541-544` пишут FlatManifest/VarintManifest (имена, размеры, хэши) открытым текстом. `crypto::encrypt_block` (`:480`) применяется только к блокам. MsgPack-путь (около `:620-690`) манифест только сжимает.
  - `dedup.rs:118` использует `blake3::hash` без ключа, `keyed_hash`/`derive_key` в коде нет.
  - `crypto.rs:6-12`: AAD привязан к позиции, но MAC у манифеста нет. `recovery.rs:120-129` выбирает режим AAD по полям неаутентифицированного манифеста.
  - README (`:3,39,241`) продаёт «enterprise-grade AES-256-GCM».
- **Влияние:** без ключа видны пути, классы и размеры. Неключевой хэш позволяет confirmation-of-file атаку. Атакующий с правом записи переназначает отображение файл→блок, и файл A отдаёт содержимое B. Главный клин (раздел 2.3) при этом несостоятелен.
- **Шаги:**
  1. **Шаг A (до 2.7.0):** честная threat model в SECURITY.md и FORMAT_SPEC («метаданные открыты, манифест не аутентифицирован»). Убрать из README «for untrusted storage».
  2. **Шаг B (crypto_version=2, P3 или после 2.7.0):** манифест-MAC через HMAC-SHA256 или AES-GCM-запечатанный хэш манифеста с ключом из HKDF(key, "NRA manifest"), проверка до любого чтения. Опциональное шифрование манифеста и string table. Keyed BLAKE3 для зашифрованных архивов. Envelope/KMS-wrap ключа.
  3. Тесты: подмена отображения файл→блок детектируется, downgrade crypto_version отклоняется.
- **DoD:** шаг A выполнен в 2.7.0. Для шага B есть ADR и прототип за фичей с тестами.
- **Трудоёмкость:** шаг A — S, шаг B — L. **Зависимости:** P1-05, P2-21.

#### P1-07. SECURITY.md: нет контакта, механизмы описаны неточно
- **Находки:** F045 (low), F129 (medium).
- **Область:** docs, security.
- **Проблема:**
  - Контакт `SECURITY.md:22`: «[security contact — add your email here]».
  - В `:31-38` заявлен «SHA-256», а в коде используются CRC32 и BLAKE3.
  - На `:3-5` лежит внутренняя записка владельца об утечке. Private vulnerability reporting выключен (F128).
- **Влияние:** сообщить об уязвимости некуда. Пользователи переоценивают гарантии.
- **Шаги:**
  1. Записку убрать (P0-02).
  2. **[GATED]** Включить GitHub Private Vulnerability Reporting и дать на него ссылку или реальный email.
  3. Переписать Security Features по факту: AES-256-GCM + AAD v1, BLAKE3 для чанков, CRC32 только для обнаружения порчи. Добавить разделы Threat Model и Non-goals из P1-06. Язык EN.
- **DoD:** в SECURITY.md нет плейсхолдеров и внутренних заметок, механизмы описаны так, как они реализованы.
- **Трудоёмкость:** S. **Зависимости:** P0-02, P1-06.

#### P1-08. CLI врёт о результате: verify-beta без BLAKE3, коды выхода 0 при ошибках
- **Находки:** F093 (medium), F092 (medium, confirmed).
- **Область:** cli.
- **Проблема:**
  - `nra-cli/src/main.rs:174` обещает «CRC32 + BLAKE3 check on every chunk». В `:920-936` хэши не вычисляются, выводится «valid binary BLAKE3». Фазз-прогон (`/tmp/nra-audit/cli3`): verify поймал 1 бит-флип из 60.
  - `check-beta` при порче (`:554-562`) и `push` при HTTP-ошибке (`:856-865`) возвращают `Ok(())`.
- **Влияние:** проверка целостности бесполезна в автоматизации. Пользователь думает, что получил криптографическую проверку.
- **Шаги:**
  1. Для каждого чанка пересчитывать blake3 распакованных байтов и сравнивать с `hash`.
  2. Выяснить, почему 59 из 60 бит-флипов ни на что не влияют (паддинг? неиспользуемые поля?), и включить эти области в покрытие CRC или в валидацию.
  3. Коды выхода: 0 — OK, 1 — ошибка использования или I/O, 2 — найдена порча, 3 — удалённая ошибка. Документировать в `--help`. Ошибки писать в stderr.
- **DoD:** тест с подменой байта чанка и пересчитанным CRC ловится verify-beta с exit 2. `push` на недоступный сервер даёт exit 3.
- **Трудоёмкость:** M. **Зависимости:** P1-09.

#### P1-09. Регрессионные тесты CLI, сервера и malformed-входа
- **Находки:** F112 (medium).
- **Область:** testing, cli.
- **Проблема:** `nra-cli/tests` не существует, `#[test]` в nra-cli и nra-registry — 0. `benches/` пуст. Ни один из подтверждённых дефектов (traversal, symlink, unpack legacy, append, коды выхода) не был бы пойман.
- **Шаги:**
  1. `nra-cli/tests/cli.rs` на assert_cmd + tempfile: roundtrip pack-beta/unpack-beta (вложенные каталоги, юникод), evil.tar/evil.zip, symlink-петля, нечитаемый файл, коды выхода check-beta/verify-beta, `--help` для каждой команды из README.
  2. Интеграционные тесты registry-server через `tower::ServiceExt::oneshot` (подробности в P2-18).
  3. Удалить пустой `benches/`.
- **DoD:** не меньше 15 CLI-тестов в CI, все P0-сценарии покрыты.
- **Трудоёмкость:** M. **Зависимости:** P0-01, P0-07.

#### P1-10. Атомарная и crash-safe запись: BetaWriter, NraWriter, delta_pack
- **Находки:** F007 (medium), F006 (medium, partially).
- **Область:** core-format.
- **Проблема:**
  - `beta_writer.rs:542,686` и `writer.rs:184` используют `File::create(path)` без tmp+rename и без fsync. Перезапись сначала усекает старый архив.
  - `delta.rs:147-181,307-325` дописывает в EOF и перезаписывает заголовок без барьера `sync_data`. `flags` сбрасываются в 0, а там хранится размер блока (`format.rs:37`). Версия перезаписывается на текущую. По F006 схема append-only смягчает риск, но без fsync заголовок может попасть на диск раньше данных.
- **Влияние:** сбой во время save уничтожает архив. Параллельный mmap-читатель получает SIGBUS. delta теряет block_size.
- **Шаги:**
  1. Общий `io::atomic_write`: запись в `*.nra.tmp`, flush, `sync_all`, `rename`, fsync каталога.
  2. delta: данные и манифест → `sync_data()` → заголовок → `sync_data()`. Сохранять `old_header.flags` и `version` (или мигрировать явно). Как опция — copy-on-write через tmp+rename.
  3. Тест с инъекцией ошибки Write посередине: старый архив остаётся валидным.
- **DoD:** тест с обрывом проходит. `grep File::create` в writer-путях заменён на atomic_write.
- **Трудоёмкость:** M. **Зависимости:** нет.

#### P1-11. deploy_and_test.py: пароль открытым текстом и выгрузка приватного дерева
- **Находки:** F030 (medium, partially), F031 (medium), F131 (medium).
- **Область:** security, hygiene.
- **Проблема:**
  - `deploy_and_test.py:8,45-50` пишет `SERVER_PASS` в `.env.server`, а `.env*` нет в `.gitignore`.
  - `:111-115,183`: `StrictHostKeyChecking=no`, `send "{password}\r"` без экранирования для Tcl.
  - `:60`: `chmod 0o755` на временный `.exp` с паролем.
  - `:86-100`: `tar -czf .` уносит `.private/`, `scratch/`, `.env.server` и `nra-gui` на удалённый сервер.
  - Сейчас файла `.env.server` нет, то есть утечки не было.
- **Влияние:** случайный `git add .` публикует root-пароль. Возможен MITM. Приватные материалы копируются на внешний сервер.
- **Шаги:**
  1. `.env*` в `.gitignore` (сделать вместе с P0-02).
  2. Перейти на SSH-ключи и `ssh -o BatchMode=yes`, отказаться от expect.
  3. Для хоста использовать known_hosts или `accept-new`.
  4. Архив собирать через `git archive HEAD`.
  5. Сам скрипт перенести в `.private/`.
- **DoD:** в репозитории нет кода, который сохраняет пароли. `git check-ignore .env.server` находит файл.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P1-12. nra-gui: HMAC-секрет в коде, проприетарный код внутри MIT-дерева
- **Находки:** F040 (medium), F109 (medium, partially), F171 (medium).
- **Область:** security, strategy.
- **Проблема:**
  - `nra-gui/src/license.rs:11` содержит симметричный `LICENSE_SECRET`. Подпись урезана до 64 бит (`:143-149`), сравнение не constant-time. Тест `print_demo_keys` (`:209-221`) печатает валидные ключи.
  - GUI лежит в MIT-репо со своим `.git` и без Cargo.toml, при этом `.gitignore:29-30` описывает его как «separate repo».
  - Утверждение про `unwrap` в `main.rs:540` опровергнуто (см. Приложение B).
- **Влияние:** Enterprise-ключ можно сгенерировать командой `strings`. Юридическая неясность MIT и Proprietary. Монетизация до PMF.
- **Шаги:**
  1. Проверить `git log --all -- nra-gui/` в основном репо.
  2. **[GATED]** Вынести GUI в отдельный приватный репозиторий. Если он есть в истории, почистить в том же проходе, что P0-02.
  3. Заморозить лицензионный код. При возобновлении перейти на ed25519 (приватный ключ на сервере выдачи). Удалить `print_demo_keys`. Ротировать секрет.
  4. Распаковку в GUI перевести на общий `extract_all` (P0-01).
- **DoD:** в дереве NRA нет `nra-gui/`. В .gitignore и README нет упоминаний платного GUI.
- **Трудоёмкость:** M. **Зависимости:** P0-01, P0-02.

#### P1-13. MCP-сервер: запись по любому пути и неограниченная выдача в контекст LLM
- **Находки:** F029 (medium, partially).
- **Область:** security, python.
- **Проблема:**
  - `nra-python/nra_datasets/mcp_server.py:81-86`: `abspath(dest_path)` → `makedirs` → `open('wb')`, без корня.
  - `:88-100`: текст или base64 возвращается без лимита.
  - `:60`: клиенту отдаётся `traceback.format_exc()`.
- **Влияние:** prompt injection из содержимого архива приводит к `nra_extract` в `~/.zshrc`, то есть к RCE от имени пользователя. DoS контекста.
- **Шаги:**
  1. Корень `NRA_MCP_ROOT` с проверкой `realpath` и префикса. Без флага `overwrite` не перезаписывать.
  2. Лимит 256 КиБ с обрезкой. Traceback не отдавать. Помечать выдачу как untrusted data.
  3. Как альтернатива: перенести MCP в labs (P3-07) и не поставлять в wheel.
- **DoD:** тест: `dest_path` вне корня даёт ошибку. Выдача ≤ 256 КиБ.
- **Трудоёмкость:** S. **Зависимости:** P3-07 (решение о судьбе модуля).

#### P1-14. Holographic Fallback тихо подменяет повреждённый файл данными соседа или нулями
- **Находки:** F037 (medium).
- **Область:** core, integrity.
- **Проблема:** `nra-core/src/self_healing.rs:55-92` при ошибке возвращает `Ok(reader.read_file(neighbor))` или `Ok(vec![0u8; size])`, об этом сообщает только `eprintln`. `get_vector_index().read().unwrap()`.
- **Влияние:** повреждение или атака превращается в успешное чтение чужих данных, модель обучается на неверных парах.
- **Шаги:**
  1. Ввести тип результата `Recovered { source_id }` / `Err`. Фоллбэк только по явному opt-in с метрикой.
  2. Никогда не возвращать `Ok` с нулями.
  3. `unwrap` на lock заменить ошибкой.
- **DoD:** по умолчанию повреждённый блок даёт `Err`. Тест.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P1-15. SHM-кэш и thread-local кэш: гонки, «рваные» чтения, ключ без идентификатора архива
- **Находки:** F033, F034, F036 (medium), F035 (low), F012 (medium).
- **Область:** core, security.
- **Проблема:**
  - `shm_cache.rs:136-189`: SIGBUS до `ftruncate` у подключающегося процесса. `:220-224,259-262`: неатомарный `magic`, публикуется до инициализации.
  - `:834-893,646-664,517-541,383-392`: TOCTOU при вытеснении и в quantum-буфере без ref_count, «рваное» чтение смеси двух блоков.
  - `:576-589`: busy-loop без sleep. Кросс-процессное время строится от своего `Instant`. `inner_offset+length` без checked. Нет `shm_unlink` (около 288 МБ в `/dev/shm`).
  - `:360-363,621-625`: ключ только по `block_offset`. Для зашифрованных архивов в SHM лежит открытый текст.
  - `beta_reader.rs:169-171,1096-1104`: `LAST_BLOCK` ключуется по адресу reader, после drop/reopen возможен ABA.
- **Влияние:** тихая порча обучающих данных и падения воркеров, как только SHM включён (D4: по умолчанию выключен). Открытый текст в разделяемой памяти.
- **Шаги:**
  1. До 2.7.0 выбрать одно:
     - (a) исправить: seqlock или составное атомарное слово state+refcount, `AtomicU64 magic` с Release/Acquire, ожидание через `fstat` размера ≥ TOTAL, uuid архива в слоте, имя сегмента из uuid, `CLOCK_MONOTONIC`, backoff и дедлайн, unlink последним пользователем;
     - (b) убрать SHM из публичного API 2.7.0 и перенести в labs.
  2. Для зашифрованных архивов SHM запрещён по умолчанию.
  3. `LAST_BLOCK` ключевать по `(archive_uuid, reader_id: AtomicU64, offset)` и очищать в Drop.
- **DoD:** стресс-тест из N процессов с конкурентным вытеснением и хэш-проверкой каждого прочитанного блока проходит 0 рассогласований. Либо SHM отсутствует в 2.7.0.
- **Трудоёмкость:** M. **Зависимости:** нет.

#### P1-16. DDP-сэмплер: ZeroDivisionError и Rust-паника через FFI
- **Находки:** F071 (medium, confirmed), F072 (medium).
- **Область:** python.
- **Проблема:**
  - `nra-python/nra_datasets/pytorch_ddp.py:111-116`: `math.ceil(padding_needed / len(indices))` при пустом шарде (`/tmp/nra-audit/py/t_ddp.py`).
  - `nra-python/src/lib.rs:719-721`: `shard(world_size=0)` даёт `step_by(0)` → `PanicException`.
- **Влияние:** на маленьком датасете или валидации часть рангов падает, остальные виснут в collective.
- **Шаги:**
  1. Паддинг как в `torch.utils.data.DistributedSampler`: глобальная перестановка → дополнение до `padded_size` → срез `[rank:padded_size:num_replicas]`.
  2. `shard`/`shard_block_window` возвращают `PyResult`, валидируют `world_size>0`, `rank<world_size`, `window_size>0`, `files_per_block>0`. В nra-core — Result.
- **DoD:** тесты N<world_size и N%world_size≠0: объединение по рангам покрывает все индексы. Некорректные аргументы дают `ValueError`.
- **Трудоёмкость:** S. **Зависимости:** P1-17 (новый API шардирования).

#### P1-17. Облачный egress: шардирование по файлам раздаёт каждый блок всем воркерам
- **Находки:** F048 (high, confirmed), F049 (medium, confirmed), F068 (medium).
- **Область:** cloud-perf.
- **Проблема:**
  - `nra-core/src/sampler.rs:153-154`: `perm.skip(rank).step_by(world_size)` на перестановке, где файлы блока идут подряд (`:108-120`). `pytorch.py:1325-1326` умножает world на num_workers. Каждый воркер держит свой CloudArchive (`:1062`).
  - Логические блоки `idx/files_per_block=50` (`sampler.rs:92,110`, `pytorch.py:867`) не совпадают с физическими (`beta_writer.rs:222` `median*32` с clamp от 256 KiB до 8 MiB) и тем более после lensing.
  - Map-style `NRACloudDataset` (`pytorch.py:603-687`) с `DataLoader(shuffle=True)` обходит block_window, который принудительно включается только в iterable (`:920-926`).
- **Влияние:** egress растёт примерно в `min(files_per_block, W)` раз. Это главная механика «623.5 MB против 106.3 MB».
- **Шаги:**
  1. Группы строить из манифеста: `file_id → block_offset` первого чанка (`get_file_block_offset`). Сэмплер получает `Vec<Vec<usize>>`, `files_per_block` объявить устаревшим.
  2. Шардирование по блокам: детерминированно перемешать блоки или окна → `blocks.skip(rank).step_by(world)` → shuffle внутри своих блоков. Ровность эпохи обеспечить padding/drop_last на уровне блоков.
  3. `NRABlockAwareSampler` для map-style. Предупреждение или исключение, если `NRACloudDataset` используется с `RandomSampler`.
  4. Регресс-тест: множества block_offset у W воркеров не пересекаются, суммарный egress ≈ размер архива (±5%).
- **DoD:** тест проходит. Метрика `bytes_fetched/archive_size ≤ 1.05` на фикстуре с 8 воркерами.
- **Трудоёмкость:** M. **Зависимости:** нет. Предусловие для P3-02.

#### P1-18. Prefetch ставит в очередь всю эпоху: вымывание кэша, неотменяемые задачи, искажённые метрики
- **Находки:** F051 (high, confirmed), F057 (medium), F065 (low).
- **Область:** cloud-perf.
- **Проблема:**
  - `nra-python/src/lib.rs:603-604`: `next_block_offsets(&refs, refs.len())`, а цикл `:608-640` ограничивает только параллелизм (2..16). FIFO-кэш 64..512 блоков.
  - `:595-597,626-633,680-688`: `abort()` родителя не отменяет порождённые `tokio::spawn`. `async_reader.rs:514-516`: offset после паники навсегда остаётся в `in_flight`.
  - `async_reader.rs:392-406`: «RTT» — это время полного GET блока, ожидающие не учитываются. Concurrency выбирается по этой метрике.
- **Влияние:** двойной egress, пилообразная скорость, старые загрузки вытесняют кэш новой эпохи.
- **Шаги:**
  1. Скользящее окно: курсор потребителя (`AtomicUsize`, обновляется из `read_file`), in-flight + готовые непрочитанные ≤ `min(lookahead, max_cache_blocks/2)`. Пинить prefetched-блоки до первого чтения.
  2. `JoinSet`/`CancellationToken`, `abort_all` при смене schedule. RAII-guard для `in_flight`.
  3. Метрики: отдельно TTFB и throughput. Счётчики hit/miss/coalesced_wait/prefetched_evicted_unused. Concurrency по BDP.
- **DoD:** на фикстуре `prefetched_evicted_unused == 0` при lookahead < cache. Смена эпохи не оставляет активных загрузок старой эпохи (тест).
- **Трудоёмкость:** M. **Зависимости:** P1-17. Связано с P2-04.

#### P1-19. HTTP-слой: нет ETag/If-Match, узкий retry, no_proxy, переполнения, устаревший HttpReader
- **Находки:** F053 (medium, confirmed), F106 (medium), F046 (low), F107 (low), F066 (часть про HttpReader).
- **Область:** cloud-perf, security.
- **Проблема:**
  - `nra-registry/src/http_stream.rs:39-108`: только заголовок `RANGE`. Retry только на ошибке send и 503. 429/500/502/504, ошибка тела и короткое тело не ретраятся. Backoff без jitter, 3 попытки.
  - `:25-30`: `no_proxy()`, общий таймаут 300 с. `unwrap_or_else(|_| Client::new())` молча теряет настройки.
  - `:45`: `offset + length - 1` без checked.
  - `http_reader.rs:38,50`: лимит манифеста 1 GiB вместо 64 MiB. `:102-107`: LZ4 не реализован. `nra-registry/src/lib.rs:1-3` реэкспортирует его. `indicatif` и `thiserror` не используются.
  - Нет политики редиректов (возможен SSRF через 30x).
- **Влияние:** тихое чтение новой версии объекта по старым смещениям. Эпоха падает на троттлинге S3. Стриминг не работает за корпоративным прокси.
- **Шаги:**
  1. Сохранять ETag из первого ответа, во все Range добавлять `If-Match`, на 412 возвращать типизированную `ObjectChanged`.
  2. Retry на 408/429/5xx, ошибки тела и короткое тело: full jitter, `Retry-After`, 5–8 попыток с бюджетом времени.
  3. `connect_timeout` 10 с, `read_timeout` 30 с. Уважать `*_PROXY`. `redirect(Policy::limited)` в пределах того же хоста. Только https (http по флагу для localhost). Проверять статус 206 до чтения тела.
  4. `checked_add` для диапазонов, лимит манифеста из `limits.rs`.
  5. Удалить `HttpReader` (или спрятать за фичей `legacy-v1`). cargo-machete в CI.
- **DoD:** тесты на mock-сервере: 429→успех, 412→`ObjectChanged`, обрыв тела→retry, редирект на чужой хост отклоняется.
- **Трудоёмкость:** M. **Зависимости:** нет.

#### P1-20. CI: платформенная матрица и артефакты релиза CLI
- **Находки:** F124 (medium), F127 (medium).
- **Область:** ci-release.
- **Проблема:**
  - `ci.yml:14-16` гоняет Rust только на ubuntu. `build_test.yml:32-51` собирает aarch64 кросс-компиляцией без проверки, `publish.yml:25-26` тоже.
  - `release.yml:17-41` собирает CLI только для linux x86_64 и windows. У `nra-cli` `default = ["fuse"]`, а fuser Unix-only, поэтому Windows, вероятно, упадёт. Нет macOS, SHA256SUMS и provenance.
- **Шаги:**
  1. `rust_ci` матрицей по ubuntu-latest, macos-14, windows-latest.
  2. aarch64 на нативном `ubuntu-24.04-arm` с `pip install dist/*.whl && pytest`.
  3. release: Windows с `--no-default-features`, плюс macos aarch64/x86_64 и linux aarch64. Архивы, SHA256SUMS, `actions/attest-build-provenance`. Рассмотреть cargo-dist.
- **DoD:** зелёная матрица на PR. Dry-run релиза даёт бинарники для 5 целей с контрольными суммами.
- **Трудоёмкость:** M. **Зависимости:** P0-08.

#### P1-21. Supply-chain и защита репозитория
- **Находки:** F120, F121, F122, F128 (medium).
- **Область:** ci-release, security.
- **Проблема:**
  - `publish.yml:117-123` публикует через долгоживущий `PYPI_API_TOKEN` с `--skip-existing`. Environment нет.
  - Actions пиннуты по тегам (`checkout@v4`, `maturin-action@v1` и т.д.), нет `dependabot.yml`, Dependabot alerts возвращают 404.
  - `edition = "2024"` без `rust-version`, нет `deny.toml` и `rust-toolchain.toml`.
  - main не защищён, PVR выключен, нет CODE_OF_CONDUCT, PR-шаблона и CODEOWNERS.
- **Шаги:**
  1. **[GATED]** Настроить PyPI Trusted Publisher (repo, `publish.yml`, environment `pypi` с required reviewers). `permissions: id-token: write`, `pypa/gh-action-pypi-publish` с attestations. Убрать `--skip-existing`, удалить секрет.
  2. Пиннинг actions по SHA. `.github/dependabot.yml` (github-actions, cargo, pip; weekly). **[GATED]** Включить alerts.
  3. `rust-version = "1.85"` и job `cargo +1.85 check`. `deny.toml` + `cargo-deny-action` (advisories, licenses, bans, sources).
  4. **[GATED]** Ruleset на main: required checks, запрет force-push и удаления. Включить PVR. Добавить CoC, PR-шаблон, CODEOWNERS.
- **DoD:** публикация без долгоживущего токена. `cargo deny check` в CI. main защищён.
- **Трудоёмкость:** M. **Зависимости:** P0-02 (force-push нужен до включения защиты).

### P2 — качество, производительность, DX

#### P2-01. Логирование вместо println!/eprintln! в библиотеке
- **Находки:** F016 (medium), F081 (low).
- **Проблема:** около 40 вызовов вне тестов: `beta_writer.rs:138-154,278,353,561,711`, `delta.rs:355`, `recovery.rs:265-334`, `beta_reader.rs:438,1177,1930,2391`, `ebpf_prefetcher.rs:14`, `bit_slicer.rs`. stdout ломает CLI-пайпы и JSON-RPC MCP по stdio.
- **Шаги:** `tracing`/`log` на уровне debug. Статистику возвращать структурами (`SaveReport`, `DeltaReport`). Печать только в nra-cli. В Python — `pyo3-log`.
- **DoD:** `grep -n 'println!\|eprintln!' nra-core/src` пуст вне тестов.
- **Трудоёмкость:** M. **Зависимости:** нет.

#### P2-02. Типизированные ошибки и корректные Python-исключения
- **Находки:** F017 (low), F073 (medium).
- **Проблема:** `format.rs:63` возвращает `Result<_, &'static str>`. `recovery.rs:10,283` использует anyhow в библиотеке. `dedup.rs:253,289` возвращает `Result<_, String>`. `nra-python/src/lib.rs:175,201,214,246,259` превращает любую ошибку в `PyKeyError`, включая «нет ключа» и CRC.
- **Шаги:** `nra_format::Error` (thiserror) с вариантами Io, Corrupt, LimitExceeded, UnsupportedVersion, Crypto, NotFound. Сохранить `From<Error> for io::Error`. В Python через `create_exception!` завести `nra.NraError`, `IntegrityError`, `CryptoError`, маппинг NotFound→KeyError, остальное → свои исключения.
- **DoD:** тест: чтение зашифрованного архива без ключа даёт `CryptoError`, битый блок — `IntegrityError`.
- **Трудоёмкость:** M. **Зависимости:** P2-03.

#### P2-03. Разбор god-файла beta_reader.rs и единый FlatManifestView
- **Находки:** F019 (medium), F015 (low).
- **Проблема:** 3023 строки. Четыре копии decrypt+decompress (`beta_reader.rs:973-987,1204-1218,1330-1338,1464-1472`). Смещения v3/v4/v5 скопированы в пяти местах (`manifest.rs:805-937` и `open()`).
- **Шаги:** модули `archive/open.rs`, `block/load.rs` (единый `load_block`: CRC → decrypt → decompress с лимитом), `cache.rs`, `prefetch/` (за фичами), `read.rs`. `FlatManifestView<'a>::parse` с однократной валидацией. fuzz на `load_block`.
- **DoD:** одна реализация загрузки блока. Файлы ≤ 800 строк. Тесты и fuzz зелёные.
- **Трудоёмкость:** L. **Зависимости:** P0-05, P0-06.

#### P2-04. Кэш блоков: настоящий LRU с лимитом в байтах, O(1) индекс блоков
- **Находки:** F052 (medium, confirmed), F058 (medium).
- **Проблема:** `async_reader.rs:282-301,368-387`: FIFO, `order.remove(0)` и `contains` за O(n), вытесняются ячейки in-flight. `beta_reader.rs:1150-1154`: дубли в order. `async_reader.rs:259-270`: линейный `chunk_table.iter().find` на каждый блок.
- **Шаги:** `quick_cache`/`lru` с весом по байтам, admission (TinyLFU). Не вытеснять незавершённые ячейки. Общая реализация для sync и async. `HashMap<u64, BlockMeta>` строить в `open`.
- **DoD:** бенч: hit-rate на повторяющемся паттерне ≥ LRU-эталона. `ensure_block_loaded` за O(1).
- **Трудоёмкость:** M. **Зависимости:** P1-18.

#### P2-05. Холодный старт: манифест N+1, рантайм на каждый архив
- **Находки:** F050 (medium, confirmed), F056 (medium), F087 (low).
- **Проблема:**
  - `async_reader.rs:76-141`: два последовательных GET и полная материализация манифеста.
  - `pytorch.py:660/687` и `:958/1062`: CloudArchive создаётся в главном процессе и в каждом воркере.
  - `nra-python/src/lib.rs:443-455`: `Runtime::new()` на каждый архив (при 16 воркерах на 64 ядрах около 1000 потоков). `lib.rs:600,658`: `unwrap` на Mutex.
- **Шаги:**
  1. Спекулятивный GET первых 1–4 MiB.
  2. Кэш манифеста на диске по ключу URL+ETag.
  3. Передавать в воркеры компактный индекс вместо повторного open. В главном процессе хватит лёгкого `nra.cloud_file_ids(url)`.
  4. Один рантайм на процесс (`OnceLock` + проверка pid) с 2–4 потоками и общий `reqwest::Client`.
  5. `unwrap` → `PyRuntimeError`.
  6. Футер и шардированный индекс — в формате v4 (P3-02).
- **DoD:** на 8 воркерах манифест скачивается 1 раз. Число потоков tokio на процесс ≤ 4.
- **Трудоёмкость:** L. **Зависимости:** P1-19.

#### P2-06. Коалесинг Range-запросов и облачный профиль блоков
- **Находки:** F054 (medium).
- **Проблема:** `async_reader.rs:312,404`: один GET на блок, соседние не объединяются. Solid-блок до 8 MiB качается ради одного сэмпла, over-fetch до ~32x.
- **Шаги:** объединять смежные offsets окна (gap < 256 KiB). Блоки > 8 MiB читать параллельными поддиапазонами. Профиль «cloud-random»: малые блоки или независимые zstd-фреймы (связь с P3-09).
- **DoD:** бенч: число запросов на окно снижается ≥ 3x при последовательном доступе.
- **Трудоёмкость:** L. **Зависимости:** P2-04.

#### P2-07. Дисковый hot-tier для облачных архивов
- **Находки:** F055 (medium).
- **Проблема:** `pytorch.py:1058-1080`: MetamorphicManager работает только в не-облачной ветке. SHM подключается только в `BetaReader::open` (`beta_reader.rs:430-440`). `metamorphic.py:26-30` строится вокруг локального пути.
- **Шаги:** опциональный дисковый кэш в AsyncBetaReader: ключ URL+ETag+offset, tmp+rename, лимит в байтах, LRU по atime, общий между воркерами. Документировать `hot_cache_dir`.
- **DoD:** вторая эпоха на фикстуре даёт egress ≈ 0.
- **Трудоёмкость:** L. **Зависимости:** P1-19, P2-04.

#### P2-08. eBPF: фича не компилируется, UB с висячим указателем, build.rs
- **Находки:** F059, F060, F011 (medium, confirmed), F021 (low).
- **Проблема:**
  - `ebpf_prefetcher.rs:113`: impl без `cfg` дублирует методы (E0592).
  - `beta_reader.rs:485-507`: `&reader as *const Self`, после чего `Ok(reader)` перемещает структуру, а бесконечный поток опроса продолжает разыменовывать указатель (`ebpf_prefetcher.rs:87-97`).
  - `build.rs:9-30`: `unwrap` на OUT_DIR, `to_str().unwrap()` (кириллица в пути), `rerun-if-changed` печатается только при успехе, `panic!` без clang.
- **Шаги:**
  1. Решение по умолчанию: перенести в `nra-accel`/labs (P3-07).
  2. Если оставлять: `cfg` на impl, `Arc` + `Weak` в колбэке, `AtomicBool stop` + `join` в Drop, job `cargo check --features ebpf` на Linux.
  3. build.rs: всегда печатать `rerun-if-changed=build.rs`, передавать `Path` без `to_str`, ошибки через `cargo:warning`.
- **DoD:** `cargo check --features ebpf` зелёный или фича удалена. Нет лишних пересборок nra-core.
- **Трудоёмкость:** M. **Зависимости:** P3-07.

#### P2-09. GPU/GDS фиктивны; nra-tensor — мёртвый крейт
- **Находки:** F062 (medium), F176 (low), F067 (medium), F108 (medium).
- **Проблема:**
  - `gpu_decompress.rs:9-40`: `extern "C"` без `.cu` и без `rustc-link-lib`. Fallback на CPU+rayon.
  - `gpu_direct.rs:25-43,109-116`: `posix_memalign` + `copy_nonoverlapping` и `is_gpu_mapped: true`.
  - Фичи `cuda = []` и `gds = []` пустые, в vision помечены «[x] Выполнено».
  - `nra-tensor`: никем не используется, `kvik-rs` на Linux безусловно (`Cargo.toml:15-16`), `&mut *(gpu_ptr as *mut u8)` (`lib.rs:251`), `header_size` без лимита (`:169-173`), underflow (`:198-199`).
- **Шаги:**
  1. Переименовать в `batch_decompress_cpu`, убрать `is_gpu_mapped=true`. Удалить фичи cuda/gds или пометить `experimental, not implemented`. В `hardware_layer` не выбирать «gpu» без устройства.
  2. nra-tensor исключить из workspace или удалить (зафиксировать в ADR).
  3. Вместо своего GPU-пути сделать пример `DALI external_source` поверх `NRAIterableDataset`.
- **DoD:** в core нет кода, выдающего CPU-путь за GPU. `cargo build --workspace` на Linux не тянет kvik-rs.
- **Трудоёмкость:** M. **Зависимости:** P3-07.

#### P2-10. IoUringReader без sqpoll: обычный pread, блокирует tokio, усечение буфера
- **Находки:** F063 (medium).
- **Проблема:** `io_uring_reader.rs:199-215`: `rio::new()` не используется. `:355-376`: `try_clone()` + одиночный `read_at` + `truncate`. `:379-383`: sync I/O внутри `async fn`. Заброшенный `rio 0.9` подключён на Linux безусловно.
- **Шаги:** без sqpoll не создавать ring. Цикл до полной длины с `UnexpectedEof`. `spawn_blocking`. rio заменить на `io-uring` за фичей.
- **DoD:** короткое чтение возвращает ошибку. rio нет в дереве зависимостей по умолчанию.
- **Трудоёмкость:** S. **Зависимости:** P2-28.

#### P2-11. AI-prefetcher: глобальный Mutex в горячем пути, неограниченная карта переходов
- **Находки:** F064 (medium).
- **Проблема:** `beta_reader.rs:721-724`: `lock().unwrap().record_transition` на каждом `read_file`. `:49-79`: `HashMap<u64, HashMap<u64, usize>>` без лимита, `to_string` на каждое чтение, `enabled: true` по умолчанию.
- **Шаги:** выключить по умолчанию, top-k на блок, `try_lock` или thread-local, u32 вместо String. Ablation-бенч в bench/harvest. Иначе перенести в labs.
- **DoD:** по умолчанию выключен. Память ограничена.
- **Трудоёмкость:** S. **Зависимости:** P3-07.

#### P2-12. CDC зависит от переменных окружения: паника и недетерминизм
- **Находки:** F010 (medium).
- **Проблема:** `dedup.rs:150-189` читает `NRA_CDC_MIN/AVG/MAX/BYPASS`. `FastCDC::new` делает `assert!` (fastcdc-3.2.1). Параметры CDC не сохраняются в манифест.
- **Шаги:** `ChunkerConfig` с валидацией (Result), явно передаётся в BetaWriter и delta. Env читать только в CLI и Python. Параметры писать в `BetaSummary`, delta берёт их оттуда.
- **DoD:** `NRA_CDC_MIN=1` даёт ошибку, а не панику. Одинаковый вход даёт байт-в-байт одинаковый архив.
- **Трудоёмкость:** M. **Зависимости:** нет.

#### P2-13. Совместимость Python-реализации и holographic-чтения на v6
- **Находки:** F074 (medium, partially), F075 (medium), F076 (medium).
- **Проблема:**
  - `pure_python_reader.py:121` читает только v6, а Rust по умолчанию пишет v5 (`beta_writer.rs:54`).
  - `:231-237`: zstd без `max_output_size`, LZ4 и шифрование не поддерживаются.
  - `:386-412`: `PurePythonBetaWriter` не сортирует id, поэтому бинарный поиск в Rust их не находит.
  - `read_file_holographic` не работает на varint-манифесте (`nra-python/src/lib.rs:285-295`).
- **Шаги:**
  1. Поддержать чтение v5 и zstd через `decompressobj`. Для LZ4 и шифрования — явная ошибка с подсказкой.
  2. Сортировать записи по байтам UTF-8.
  3. `read_file_holographic` должен использовать тот же lookup, что `read_file`.
  4. Кросс-тесты Rust↔Python на всех комбинациях и прогон test vectors из P1-05.
- **DoD:** матрица кросс-тестов зелёная.
- **Трудоёмкость:** M. **Зависимости:** P1-05.

#### P2-14. jit_converter: слабый ключ кэша, pickle, гонка .tmp, TypeError в warnings
- **Находки:** F044 (medium), F077 (medium).
- **Проблема:**
  - `jit_converter.py:46-66`: ключ кэша — класс плюс длина.
  - `:93`: `.ready` принимается без проверки.
  - `:147-152`: `pickle.dumps`.
  - `:257-258`: общий `.tmp`.
  - `:128`: `warnings.warn(..., RuntimeError)` → TypeError, temp-файлы остаются.
- **Шаги:**
  1. Fingerprint содержимого (relpath, size, mtime).
  2. Кэш-каталог 0o700 с проверкой владельца.
  3. Временные файлы через `mkstemp` + `os.replace`.
  4. Безопасная сериализация вместо pickle.
  5. `RuntimeWarning` или `raise ... from e`, очистка в `finally`.
- **DoD:** тесты: два разных датасета одинаковой длины получают разные кэши. Ошибка конвертации сохраняет исходное исключение.
- **Трудоёмкость:** M. **Зависимости:** нет.

#### P2-15. Качество Python-кода и CI для nra-python
- **Находки:** F078 (medium), F079 (medium), F085 (low), F084 (low), F082 (low).
- **Проблема:**
  - 10 файлов `nra-python/test_*.py` вне CI, 4 из 25 падают (`test_relativistic_balance.py:30`, `test_ddp_hf.py`).
  - Clippy на nra-python выдаёт 63 ошибки, в CI стоит `--exclude nra-python` (`ci.yml:40`).
  - pyflakes: 79 замечаний, `nra_loader.py` мёртвый.
  - Около 60 `except Exception` в `pytorch.py`, больше 20 из них с `pass`.
  - Глобальный `warnings.filterwarnings` (`pytorch.py:22`) и подмена `sys.modules['nra']` (`:24-31`).
- **Шаги:**
  1. Перенести тесты в `tests/` с `importorskip`, добавить `testpaths`.
  2. Исправить clippy и снять `--exclude`.
  3. `ruff` (F401/F841/F541) в CI.
  4. `pass` заменить на `logger.debug(exc_info=True)`.
  5. Фильтр warnings через `catch_warnings` локально. Вместо мока — флаг `HAS_RUST`.
- **DoD:** clippy и ruff без исключений в CI. Все тесты в `tests/` зелёные.
- **Трудоёмкость:** M. **Зависимости:** P0-03.

#### P2-16. Освобождение GIL при I/O и декомпрессии
- **Находки:** F080 (medium).
- **Проблема:** `nra-python/src/lib.rs:91-110` (`Archive.read_file` под Mutex без `allow_threads`) и `:365-383`.
- **Шаги:** `py.allow_threads` с клоном Arc.
- **DoD:** бенч `threaded_loader` масштабируется с числом потоков.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P2-17. Type stubs и pickle нативных объектов
- **Находки:** F083 (low, часть про stubs), F086 (info).
- **Проблема:** `.pyi` есть только для `nra_datasets.load`, нет `py.typed`. `pickle.dumps(nra.BetaArchive)` падает с TypeError.
- **Шаги:** `nra.pyi` (pyo3-stub-gen) + `py.typed`. Расширить `__init__.pyi`. `__reduce__` для BetaArchive/CloudArchive без ключа, задокументировать.
- **DoD:** mypy strict на примерах проходит. BetaArchive переживает spawn.
- **Трудоёмкость:** M. **Зависимости:** P1-04.

#### P2-18. Registry-server: auth, атомарная запись, лимиты, конфигурация
- **Находки:** F039 (medium), F103 (medium, confirmed), F104 (medium), F105 (low).
- **Проблема:**
  - `nra-registry-server/src/main.rs:102-133,250-258`: auth нет, `File::create` перезаписывает архив.
  - Путь `nra-registry-server/data` задан относительно CWD, адрес `127.0.0.1:3000` зашит, `bind().unwrap()`.
  - `:132-146,98-100`: `abort()` не отменяет `spawn_blocking`, поэтому неполный архив финализируется и отдаётся через `/archives`.
  - `:19-23`: 10 ГиБ против 512 МиБ, дубли путей не проверяются, тестов хендлера нет.
- **Шаги:**
  1. Конфиг через clap/env.
  2. Bearer-token.
  3. Запись в `.partial` с rename после finalize, явный сигнал отмены.
  4. По умолчанию 409, перезапись через `?overwrite=true`.
  5. ConcurrencyLimit/Timeout, согласованные лимиты, HashSet дублей.
  6. Интеграционные тесты. Сервер заморожен по ROADMAP, поэтому как минимум задокументировать «dev only».
- **DoD:** тесты на успех, traversal, symlink, превышение лимита, дубли и отменённую загрузку (файл не остаётся).
- **Трудоёмкость:** M. **Зависимости:** P1-09.

#### P2-19. Протокол nra://: HTTP без TLS, SSRF, CRC32 вместо хэша
- **Находки:** F024 (medium, partially), F025 (medium), F026 (low), F066 (часть про NraProtocolClient).
- **Проблема:**
  - `nra-core/src/nra_protocol.rs:193,233`: захардкожен `http://`.
  - `:214`: подпись проверяется только при заданном `pub_key`. `:270-280`: блоки проверяются по CRC32.
  - `:20-36,148,207,237,65`: host и hash не валидируются, `num_hashes` и размер ответа не ограничены, underflow при `compressed_size=0`.
  - `:89-93,165-174`: `usize.to_le_bytes` в подписи, `decode_hex` молча отбрасывает хвост.
  - `:184-190`: blocking-клиент без таймаута.
  - Внутри проекта модуль не используется: только реэкспорт в `lib.rs:136`.
- **Шаги:**
  1. По умолчанию убрать из nra-core в `nra-net`/labs (P3-07).
  2. Если оставлять: https по умолчанию, BLAKE3 в Landmark и в подписываемом сообщении, обязательный ключ или явный insecure-режим, валидация host и hash, лимиты, u64 в подписи, строгий hex, общий HTTP-слой из P1-19.
  3. Стратегически: `nra://` как fsspec-протокол поверх существующих URL (P3-05).
- **DoD:** модуль отсутствует в nra-core по умолчанию, либо тест на подмену блока с сохранённым CRC32 проходит.
- **Трудоёмкость:** M. **Зависимости:** P3-07.

#### P2-20. FUSE: коллизии имён, кэш без лимита по байтам, переполнения
- **Находки:** F041 (low).
- **Проблема:** `nra-core/src/fuse.rs:60` (`replace('/','_')`), `:36` (32 целых файла до 4 GiB), `:189-202,210-211` (offset без проверок), `:155` (`unwrap`).
- **Шаги:** настоящее дерево каталогов или суффиксы при коллизиях. Лимит кэша в байтах и чтение через `read_file_range`. Отклонять `.`, `..`, пустые id (через P0-01).
- **DoD:** тест с `a/b` и `a_b` видит оба файла.
- **Трудоёмкость:** M. **Зависимости:** P0-01.

#### P2-21. Гигиена ключей: zeroize, паника на не-ASCII, per-archive HKDF
- **Находки:** F038 (low), F047 (info).
- **Проблема:** `crypto.rs:163-186` без zeroize, `&hex_str[i*2..]` паникует на UTF-8. `recovery.rs:58`: `unwrap_or(None)` глотает ошибку формата ключа. `crypto.rs:63-91`: один статический ключ на все архивы со случайным nonce.
- **Шаги:** `Zeroizing<[u8;32]>`, `hex::decode` с проверкой ASCII, пробрасывать ошибку в recovery. HKDF-SHA256(master, salt=uuid, info="NRA block v1") в crypto_version=2 вместе с P1-06 шаг B. Документировать, что KDF нет и ключ должен быть случайным.
- **DoD:** не-ASCII ключ даёт ошибку, а не панику. Ключ затирается.
- **Трудоёмкость:** M. **Зависимости:** P1-06.

#### P2-22. CLI: UX, структура команд, legacy-стек
- **Находки:** F100 (medium), F101 (low), F094 (medium), F096 (medium), F097 (medium), F098 (low), F099 (low), F020 (low).
- **Проблема:**
  - Нет `--json`. `--zstd-level 99` принимается. Кодек задаётся строкой и парсится дважды (`main.rs:366-372`, `converter.rs:21-27`). Перезапись без `--force`.
  - Команды `pack`/`pack-beta`, `verify-beta`/`check-beta` дублируются (`main.rs:16-220`).
  - Legacy `unpack` без `create_dir_all` (`:306-311`).
  - `push` оставляет tar в CWD и не стримит (`:838-863`).
  - `convert` теряет symlink, пустые каталоги и mtime, держит в RAM батч из 1000 файлов (`converter.rs:67-111`). gzip определяется с учётом регистра (`:36-38,57-58`). Пустой архив создаётся с exit 0 (`:46-50`).
  - Legacy `NraReader`/`NraWriter` с «LZ4 not implemented» (`reader.rs:93-101`).
- **Шаги:**
  1. `clap::ValueEnum`, `range(1..=22)`, глобальные `--json`/`--quiet`/`--force`, прогресс через indicatif в stderr.
  2. Сделать BETA форматом по умолчанию (`pack`/`unpack`/`info`/`verify`/`recover`), legacy убрать в `legacy …`, `*-beta` оставить скрытыми алиасами на один релиз.
  3. Стриминг push или `NamedTempFile`.
  4. Формат определять по magic bytes, батч ограничивать объёмом, логировать пропущенные записи, bail на 0 файлов.
  5. `NraWriter` пометить `#[deprecated]`, legacy перевести в режим только чтения и конвертации.
- **DoD:** CLI-тесты (P1-09) покрывают новые флаги. `nra-cli pack` создаёт BETA-архив.
- **Трудоёмкость:** L. **Зависимости:** P1-09.

#### P2-23. bench_tool: некорректные бенчмарки
- **Находки:** F110 (medium), F111 (medium).
- **Проблема:**
  - `bench_tool/src/main.rs:71-77,127-135`: разрешение в мс, legacy NraWriter, кэш архивов в /tmp, tar переоткрывается на каждый файл.
  - `bin/benchmark_v4_hypotheses.rs:239-240`: абсолютный путь `/Users/stanislav/.gemini/…`. `:210-216`: «[УСПЕШНО]» зашито в текст отчёта. `:88`: u64 underflow.
- **Шаги:** удалить bench_tool в пользу bench/harvest и criterion (он уже есть в `nra-core/Cargo.toml:52`). Если оставлять: ns, прогрев, медиана и p95, tempdir, вердикт считать из метрик.
- **DoD:** в репозитории нет бенчмарков с предрешёнными выводами и абсолютными путями.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P2-24. Гигиена CI-конфигурации и метаданных пакета
- **Находки:** F123, F125, F133, F134, F135 (low), F136 (info).
- **Проблема:**
  - `ci.yml:33-34`: `git diff --check` после checkout ничего не проверяет.
  - Тег запускает `ci.yml` трижды (publish, release, sync_hf). `build_test.yml` с `manylinux 2_28` расходится с `auto`.
  - Открыт устаревший PR #1 «Dev».
  - `pyproject.toml:9-38`: устаревшая форма license, нет classifiers, authors расходятся с Cargo.
  - `sync_hf.yml:7,15-18`: `workflow_dispatch` никогда не срабатывает, `nra-benchmarks` не синхронизируется, ссылки на датасеты разные.
  - В ci/build_test/sync_hf нет `permissions`.
- **Шаги:**
  1. `git diff --check <base>...HEAD`.
  2. Один release.yml с общими `needs`, `build_test` через `workflow_call`.
  3. **[GATED]** Закрыть PR #1.
  4. SPDX `license = "MIT"`, classifiers, URLs.
  5. Исправить условие в sync_hf, добавить `nra-benchmarks`, один канонический датасет.
  6. `permissions: contents: read`.
- **DoD:** один прогон CI на тег, sync_hf работает вручную.
- **Трудоёмкость:** M. **Зависимости:** P1-21.

#### P2-25. Мусор в репозитории и тяжёлые ассеты
- **Находки:** F130 (medium), F152 (low), F154 (low), F115 (medium).
- **Проблема:**
  - Отслеживаются `README 2.md`, `README_RU 2.md`, `README_v2_draft.md`, `test_theme.*`, `scratch/` (18 файлов), `ai_rules.md` (119 КБ; `.gitignore:24` на уже добавленный файл не действует), `test_charts.py`, `deploy_and_test.py`.
  - 8 файлов `* 2.png`, 51 файл в `docs/assets_old`.
  - radar GIF: около 90 МБ в 10 ревизиях, в HEAD 9.7 МБ.
  - `ai_rules.md` устарел (v1.x).
- **Шаги:**
  1. `git rm` дубликатов, `git rm --cached ai_rules.md`, `scratch/` перенести в `.private/`.
  2. В `.gitignore` добавить `* 2.*`.
  3. GIF заменить на MP4/WebM/SVG вне git (Releases/HF). **[GATED]** По возможности убрать старые ревизии в том же проходе filter-repo, что P0-02.
  4. `ai_rules.md` перенести в `docs/archive/`, актуальные правила — в `AGENTS.md`.
- **DoD:** корень репозитория содержит только канонические файлы. README не грузит GIF больше 2 МБ.
- **Трудоёмкость:** S. **Зависимости:** P0-02.

#### P2-26. Документация: битые ссылки, индекс, паритет RU/EN, CONTRIBUTING
- **Находки:** F149 (medium), F150 (medium), F151 (medium), F153 (medium), F155 (low).
- **Проблема:**
  - 438 битых ссылок (`/tmp/nra-audit/broken.txt`): 375 с префиксом `nra/` (ADR_PHASE0 118, ADR_PHASE1 118, ADR_PHASE2 81 …), 62 вида `file:///Users/stanislav/Desktop/…`, 1 относительная (`scripts/RECORDING_GUIDE.md:90`).
  - README ведёт на superseded handoff 09-21 (`README.md:277`), ADR не перечислены.
  - RU и EN расходятся по разделам и цифрам.
  - 31 плоский файл без индекса.
  - В CONTRIBUTING нет nra-gui, bench/harvest и claims policy.
- **Шаги:**
  1. Скрипт замены ссылок на относительные. `path:NN` → `#LNN`.
  2. lychee в CI.
  3. Целевая структура из раздела 7 с бездатовыми живыми документами.
  4. EN канон, RU перевод, CI-проверка набора H2.
  5. Добавить в CONTRIBUTING раздел «Documentation & claims policy».
- **DoD:** lychee зелёный. `docs/README.md` индексирует всё. Паритет H2 проверяется в CI.
- **Трудоёмкость:** M. **Зависимости:** P1-03.

#### P2-27. MADV_SEQUENTIAL на всём mmap при случайном доступе
- **Находки:** F022 (low, гипотеза).
- **Проблема:** `beta_reader.rs:203-214` ставит `MADV_SEQUENTIAL` (и `MADV_HUGEPAGE` на file-backed mmap).
- **Шаги:** по умолчанию RANDOM/NORMAL, SEQUENTIAL только для unpack/verify через OpenOptions. Подтвердить бенчем.
- **DoD:** бенч random и sequential с артефактом.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P2-28. Тяжёлые обязательные зависимости nra-core → фичи
- **Находки:** F018 (medium).
- **Проблема:** `nra-core/Cargo.toml:8-45` подключает reqwest (blocking), ed25519, aes-gcm, tokio, rayon и rio без `optional`. `lib.rs:103-114` без `cfg` публикует экспериментальные модули.
- **Шаги:** фичи `crypto`, `net`, `parallel`, `io-uring`, `experimental` (`default = ["parallel","crypto"]`). Модули Stage 4 спрятать за `experimental`. Это первый шаг миграции из раздела 6.
- **DoD:** `cargo tree -p nra-core --no-default-features` не содержит reqwest, tokio и rio.
- **Трудоёмкость:** M. **Зависимости:** P3-07.

### P3 — стратегия

#### P3-01. Клин, целевой пользователь, позиционирование
- **Находки:** F169 (medium), F160 (medium, unverifiable).
- **Проблема:** в VISION (`docs/NRA_VISION_AND_IDEAS_COMBINED.md:22`) — «Web 2.0 для ИИ», NRA BROWSER/PROTOCOL. GitHub description: «The 21st Century Data Format for AI». Уникальна только комбинация свойств (`README.md:42`).
- **Шаги:** зафиксировать клин из раздела 2.3 в ROADMAP. Переписать GitHub description и первый абзац README. VISION перенести в archive. Перепроверить внешние утверждения F160 (Lance Blob V2, Parquet CDC, arXiv 2609.16731, wids) до публичного использования.
- **DoD:** одна фраза позиционирования во всех точках входа. Все внешние утверждения со ссылками проверены.
- **Трудоёмкость:** S. **Зависимости:** P1-03.

#### P3-02. Бенчмарк Phase 2 slice B, который доказывает или опровергает ценность
- **Находки:** F168 (medium, confirmed), F165 (medium, partially).
- **Проблема:** в HANDOFF 09-24:36 конкуренты помечены `skipped`, `win_claimed: false`, `comparable: false`. Корпус состоит из 32 синтетических сэмплов по 64–95 байт (ADR2:77-80). Минимальный блок 256 KiB (`beta_writer.rs:222`) даёт около 80x over-fetch на сэмпл CIFAR при global shuffle.
- **Шаги:**
  1. Корпус: гетерогенный multimodal (jpg+wav+json, 5–50 GB, с естественными дубликатами) в S3/R2.
  2. Сценарии:
     - (a) sparse 1% по ключу;
     - (b) эпоха с global shuffle;
     - (c) доставка новой версии датасета (delta).
  3. Метрики: TTFB, p50/p95, egress в байтах и USD, размер на диске, время упаковки, steps/s.
  4. Конкуренты: Lance 2.2, LitData(+Fernet), wids, MDS. Для систем без собственного шифрования — SSE-KMS.
  5. Сырые артефакты с `comparable:true` (commit, hardware, command).
  6. Для v4-формата оценить футер и шардированный индекс, per-sample frames для крупных медиа.
- **DoD:** в harness хотя бы 2 конкурента с `comparable:true`, артефакты опубликованы.
- **Трудоёмкость:** L. **Зависимости:** P1-17, P1-18, P1-19, P3-04.

#### P3-03. Числовые kill criteria и дата решения
- **Находки:** F174 (medium).
- **Проблема:** в ROADMAP Phase 3 условие сформулировано качественно. Для «4–8 weeks» от 2026-09-21 slice B «Not started».
- **Шаги:** внести в ROADMAP пороги из раздела 2.4 и дату 2026-12-15. Документ решения (go/freeze) по результатам P3-02.
- **DoD:** решение принято и записано.
- **Трудоёмкость:** S. **Зависимости:** P3-02.

#### P3-04. object_store и fsspec
- **Находки:** F166 (medium).
- **Проблема:** `nra-core/Cargo.toml:36` подключает только reqwest. `async_reader.rs:4,26` упоминает S3, но реализации нет.
- **Шаги:** `RandomAccessSource` поверх крейта `object_store` (s3/gcs/azure, IAM из env/IMDS). В Python `NRAFileSystem` (fsspec) и entry point `fsspec.specs`.
- **DoD:** `CloudArchive("s3://private-bucket/x.nra")` работает с IAM-ролью.
- **Трудоёмкость:** M. **Зависимости:** P1-19.

#### P3-05. Приоритизация интеграций и путь через существующие хабы
- **Находки:** F167 (medium), F175 (low).
- **Проблема:** есть curriculum, lensing, mcp_server, tf_jax, metamorphic, а Ray Data, DuckDB и нативный формат для HF нет. `hf_adapter.py:103` — обёртка `from_generator`. Свой протокол `nra://` и registry не дают сетевого эффекта.
- **Шаги:** порядок: PyTorch (стабилизировать) → fsspec `nra://` поверх s3/hf/https → `ray.data.Datasource` → HF packaged module → DuckDB. MCP, lensing, curriculum и tf_jax — в labs. 2–3 демо-датасета на HF Hub, технический пост, предложение backend в LitData/Ray.
- **DoD:** fsspec и Ray Data работают, демо опубликованы **[GATED]**.
- **Трудоёмкость:** M. **Зависимости:** P3-04.

#### P3-06. Зашифрованный delta и версионирование
- **Находки:** F170 (medium).
- **Проблема:** `delta.rs:70` возвращает `InvalidInput` для encrypted (решение D3). Xet уже закрывает инкрементальные обновления без шифрования.
- **Шаги:** ADR: новые блоки с новыми nonce и AAD плюс подписанный манифест нового поколения (вместе с P1-06 шаг B). Метрика «bytes uploaded per version» в P3-02.
- **DoD:** ADR и прототип за фичей.
- **Трудоёмкость:** L. **Зависимости:** P1-06, P1-10.

#### P3-07. Заморозка scope: nra-labs и разбиение на крейты
- **Находки:** F162 (medium, confirmed), F023 (info).
- **Проблема:**
  - Около 2.9K строк экспериментальных Rust-модулей плюс `mcp_server.py` компилируются безусловно (`lib.rs:94-109`).
  - В `nra_future_vision.md:62,77` стоит «[x] Выполнено» с прогнозом «2–3 раза».
  - ROADMAP:18 запрещает GUI, Registry, MCP, ANN, GPU и FUSE.
- **Шаги:** миграция по разделу 6. В vision заменить `[x]` на `[experiment, unmeasured]`. Экспериментальные модули исключить из default и из wheel.
- **DoD:** `nra-core` по умолчанию содержит только ядро (раздел 6).
- **Трудоёмкость:** XL. **Зависимости:** P0-05, P0-06, P2-03.

#### P3-08. Имя и расширение
- **Находки:** F164 (medium).
- **Проблема:** `.nra` уже занято Nero Audio Compilation. Аббревиатура NRA в англоязычном поиске ассоциируется с National Rifle Association.
- **Шаги:** до публичного 2.7.0 решить: ребрендинг пакета и расширения (magic `NRA\0` сохраняется) или полное «Neural Ready Archive» в заголовках плюс MIME `application/vnd.nra` в документации.
- **DoD:** решение записано в ADR.
- **Трудоёмкость:** S. **Зависимости:** нет.

#### P3-09. Seekable zstd как совместимый слой для незашифрованного режима
- **Находки:** F173 (low).
- **Проблема:** собственный framing (`crypto.rs:4`) несовместим с `zstdcat`.
- **Шаги:** оценить вариант «блоки = zstd frames + skippable seek table» для незашифрованного режима и учесть это в P2-06 и P3-02.
- **DoD:** ADR с измерением overhead.
- **Трудоёмкость:** M. **Зависимости:** P3-02.

#### P3-10. Тяга и публичные метрики
- **Находки:** F163 (medium, confirmed).
- **Проблема:** 0 stars, 0 forks, pushedAt 2026-05-01, PR #1, PyPI 1.0.2 с 4 загрузками в месяц. README показывает API 2.7.0.
- **Шаги:** после P1 **[GATED]** релиз 2.7.0 с меткой alpha. До релиза в Quickstart использовать `pip install git+…@<commit>`. Раз в месяц фиксировать stars, загрузки и внешние issues во входных данных для P3-03.
- **DoD:** метрики тяги в документе решения P3-03.
- **Трудоёмкость:** S. **Зависимости:** P1-*.

---

## 5. Дорожная карта по спринтам

Спринты согласованы с ROADMAP Phase 0–3:
- **Phase 0:** доверие к числам и целостность (ADR Phase 0: D2–D6);
- **Phase 1:** состояние, которое можно выпускать (ADR Phase 1);
- **Phase 2:** доказательство на harness (slice A сделан, slice B не начат);
- **Phase 3:** пилот или заморозка.

Исходный срок ROADMAP («4–8 weeks» от 2026-09-21) не выдерживается. Предлагаемый срок решения — 2026-12-15.

| Спринт | Даты | Фаза ROADMAP | Содержание | Выходные критерии |
|---|---|---|---|---|
| S0 «Стоп-кран» | 01.10–09.10 | Закрытие Phase 0 (D6) | P0-02 шаг 1 (**[GATED]** отзыв токена владельцем), P0-03, P0-04 (правило «не пушить»), P0-01, P0-05, P0-06, P0-07, P0-08, P0-09 | На чистом checkout зелёные fmt, clippy `-D warnings`, test и pytest. Malformed-фикстуры возвращают InvalidData. evil.tar/zip отклоняются. Windows `cargo check` проходит локально. Токен отозван |
| S1 «Чистая история и CI» | 12.10–23.10 | Phase 1 | P0-02 шаги 2–7 (**[GATED]** filter-repo), **[GATED]** push main с новыми workflow, P1-20, P1-21, P1-09, P1-10, P1-11, P1-14, P1-16, P1-13 | gitleaks зелёный, size-pack < 60 МБ. CI зелёный на origin по матрице ubuntu/macos/windows/arm. main защищён. OIDC настроен |
| S2 «Правда и контракт» | 26.10–06.11 | Phase 1 | P1-02, P1-03, P1-04, P1-05, P1-06 (шаг A), P1-07, P1-08, P1-12, P1-15, P1-19, P1-01 | README-smoke и link-check в CI. FORMAT_SPEC и test vectors проходят в Rust и Python. Dry-run publish даёт полный набор abi3-wheels |
| S3 «Облако и релиз 2.7.0» | 09.11–20.11 | Переход Phase 1 → Phase 2 | P1-17, P1-18, P2-04, P2-05 (минимум: один рантайм и манифест 1 раз); релиз: **[GATED]** tag v2.7.0 → **[GATED]** `NRA_PUBLISH=true` → **[GATED]** PyPI → **[GATED]** HF-датасеты и карточки | Тест egress ≈ размер архива. Все P1 закрыты. 2.7.0 устанавливается `pip install nra` на 3.9–3.13 и linux/mac/win |
| S4 «Доказательство и решение» | 23.11–15.12 | Phase 2 exit → Phase 3 | P3-04, P3-02 (прогон), P3-01, P3-03, P3-07 (шаг 1), P3-08 | В harness минимум 2 конкурента с `comparable:true`. Документ решения go/freeze. При freeze **[GATED]**: README «research prototype», архивирование |
| Бэклог P2 | параллельно, после S1 | — | P2-01…P2-28 по мере ёмкости, приоритет P2-02, P2-03, P2-15, P2-26 | Каждый пункт закрывается по своему DoD |

**Gated-шаги (только с явного «да» владельца):**
- отзыв и ротация HF-токена и секрета GUI;
- `git filter-repo` и любое переписывание истории;
- push main, dev и тегов, удаление тегов;
- закрытие PR #1;
- настройки GitHub: ruleset, PVR, Dependabot, environments, `vars.NRA_PUBLISH`;
- Trusted Publisher на PyPI, публикация и yank на PyPI;
- загрузка и изменение HF-датасетов (включая food-101) и карточек;
- публикация на crates.io;
- вынос nra-gui в отдельный репозиторий;
- архивирование репозитория.

---

## 6. Целевая архитектура крейтов и фич, путь миграции

### 6.1 Целевое состояние

| Крейт | Содержимое | Зависимости | Фичи |
|---|---|---|---|
| `nra-format` | format, limits, manifest (+ legacy JSON, `NRA\x01..\x06` только чтение), varint_manifest, checksum, codec с лимитом, `FlatManifestView`, типизированный `Error`, `safe_relative_path` | zstd, lz4_flex, blake3, crc32 (без rayon, tokio, reqwest) | `std` (по умолчанию), совместим с wasm; fuzz-таргеты |
| `nra-core` | BetaReader/BetaWriter/StreamWriter, delta, dedup (`ChunkerConfig`), crypto, recovery, sampler (блочный), кэш (LRU по байтам), async_reader, `atomic_write` | nra-format | `parallel` (rayon), `crypto` (aes-gcm, zeroize, hkdf), `async` (tokio), `shm` (unix), `io-uring` (io-uring, не rio) |
| `nra-io` (или часть nra-core под `object-store`) | `RandomAccessSource`: HTTP (ETag/If-Match, retry, таймауты), object_store s3/gcs/azure, дисковый hot-tier | reqwest, object_store | `http`, `object-store` |
| `nra-accel` | gpu_decompress, gpu_direct, ebpf_prefetcher, io_uring_reader | nra-core | `cuda`, `gds`, `ebpf`, `sqpoll` (все experimental) |
| `nra-labs` (не публикуется) | lensing, poincare_compress, self_healing, vector_index, bit_slicer, ai-prefetch, nra_protocol, MCP, curriculum | nra-core | — |
| `nra-fuse` | fuse | nra-core, fuser | unix-only |
| `nra-cli` | CLI поверх nra-core и nra-io | — | `fuse` (не по умолчанию на Windows) |
| `nra-python` | PyO3, abi3-py39 | nra-core, nra-io | зеркалит фичи ядра |
| `nra-registry(-server)` | заморожен, dev-only | nra-io | — |
| удаляются | `nra-tensor`, `bench_tool` (заменяется bench/harvest и criterion), legacy `NraWriter` (в следующем major) | — | — |
| отдельный репозиторий | `nra-gui` | git- или path-зависимость на nra-core | — |

### 6.2 Путь миграции

**Шаг 0 (S0–S1).** P0-05 и P0-06: единый `load_block` и единые лимиты внутри текущего nra-core.

**Шаг 1 (S2–S3).** Внутри nra-core развести модули по каталогам и фичам без изменения API:
- ввести фичи `crypto`, `net`, `parallel`, `io-uring`, `experimental` (P2-28);
- модули Stage 4 спрятать под `experimental`;
- реэкспорты оставить с `#[deprecated]`;
- на каждом шаге гонять `cargo test --workspace` и тест бинарной совместимости на фикстурах `nra-core/tests/fixtures` (`NRA\x01…\x06`, JSON, test vectors из P1-05).

**Шаг 2 (после 2.7.0).** Вынести `nra-format` чистым переносом с fuzz. nra-core делает `pub use nra_format::*`. Pure-Python reader прогоняется на тех же test vectors.

**Шаг 3.** Вынести `nra-accel`, `nra-labs`, `nra-fuse` и сетевой слой (`nra-io`). CLI и Python подключают их через свои фичи. Wheel по умолчанию собирается без accel и labs.

**Шаг 4 (следующий major, 3.0).** Удалить устаревшие реэкспорты, legacy `NraWriter` и `HttpReader`. Каноническая раскладка манифеста для записи — одна.

---

## 7. Документация

### 7.1 Целевая структура

```
README.md                  ≤120 строк: что это, статус/версии, install, quickstart (рабочий), матрица возможностей, Limitations, ссылки
README_RU.md               точный перевод, те же H2 (проверка в CI)
SECURITY.md                контакт/PVR, threat model, non-goals (EN)
CONTRIBUTING.md            + claims policy, bench/harvest, структура
CHANGELOG.md               Keep a Changelog, compare-ссылки
AGENTS.md                  единые правила для AI-агентов (вместо ai_rules.md)
docs/
  README.md                индекс и статусы документов
  FORMAT_SPEC.md           нормативная спецификация + test vectors
  ARCHITECTURE.md          из DEVELOPER_GUIDE_RU + whitepaper, без цифр
  BENCHMARKS.md            методология harvest + ссылки на артефакты comparable:true
  ROADMAP.md               живой, бездатовый (дата внутри)
  HANDOFF.md               живой, бездатовый
  adr/0000-phase0.md … 0002-phase2.md (+ новые ADR: crypto v2, crate split, rename)
  hf-cards/                3 HF_README_* (синхронизируются sync_hf.yml)
  dev/                     DEVELOPER_SYSTEM_PROMPT, TOOLBOX_DECISIONS
  archive/                 всё историческое, с баннером HISTORICAL в каждом файле
  assets/                  только используемые ассеты, без GIF > 2 МБ
```

### 7.2 Что удалить, объединить, архивировать

- **Удалить:**
  - `README 2.md`, `README_RU 2.md`, `README_v2_draft.md`;
  - все `docs/assets/* 2.png`;
  - `docs/assets_old/` (51 файл, история останется в git);
  - `test_theme.*`, пустой `benches/`;
  - неиспользуемые `.cast`/`preview.html` из `docs/assets`;
  - `.fonts*/` (P0-02).
- **Архивировать в `docs/archive/`:**
  - `docs/specs/specification_v1.md`, `docs/specs/nra_manifest.fbs`;
  - whitepaper EN/RU, `GENERAL_ARCHIVING_REPORT_RU.md`, `NRA_BENCHMARK_REPORTS_COMBINED.md`, `nra_speed_progression.md`;
  - `ПЛАН_v2x.md` (переименовать в `plan_v2x.md`), `NRA_IMPLEMENTATION_PLANS_COMBINED.md`;
  - `NRA_VISION_AND_IDEAS_COMBINED.md`, `nra_future_vision.md` (`[x]` заменить на `[experiment, unmeasured]`), `nra_optimization_ideas.md`, `walkthrough.md`;
  - `NRA_HANDOFF_NEXT_2026-09-21.md`, `HANDOFF_FUTURE`, `NRA_DOC_SYNC_STATUS_2026-09-21.md`;
  - `ai_rules.md` (как `ai_rules_v1.md`);
  - FPS- и упаковочные разделы README.
- **Объединить:**
  - `NRA_TESTING_AND_BENCHMARKS.md` → `BENCHMARKS.md` (только методика);
  - `NRA_ROADMAP_2026-09-21.md` → `ROADMAP.md`;
  - `NRA_HANDOFF_NEXT_2026-09-24.md` → `HANDOFF.md`;
  - ADR → `docs/adr/`;
  - `nra-python/README.md` сократить до установки, API и ссылки на корневой README.
- **Исправить:**
  - 438 ссылок (P2-26);
  - вход «Deep Documentation» в README → `docs/README.md`;
  - SECURITY.md (P1-07);
  - CONTRIBUTING (F155).

---

## Приложение A. Реестр всех находок

Verdict: `conf` — confirmed, `part` — partially, `unver` — unverifiable, `n/c` — not-checked (medium/low без независимой проверки). Колонка «План» — пункт раздела 4.

| ID | Sev | Area | Заголовок | Локация | Verdict | План |
|---|---|---|---|---|---|---|
| F000 | medium | core | Паника BetaReader::open, records_size > буфера | nra-core/src/beta_reader.rs:300-315 | conf | P0-05 |
| F001 | medium | core | expect в ленивом manifest() | beta_reader.rs:528-541 | conf | P0-05 |
| F002 | high | core | OOM: with_capacity(total_files) | varint_manifest.rs:169-178,252 | conf | P0-06 |
| F003 | medium | core | LZ4 аллокация до проверки лимита | codec.rs:291-307 | part | P0-06 |
| F004 | high | core | Zstd-бомба в манифесте NRA\x02 | manifest.rs:264-274 | conf | P0-06 |
| F005 | medium | core | Переполнение block_offset+size при срезе mmap | beta_reader.rs:1164-1185 | n/c | P0-05 |
| F006 | medium | core | delta_pack не crash-safe, flags/версия теряются | delta.rs:147-181,307-325 | part | P1-10 |
| F007 | medium | core | Writer без tmp+rename и fsync | beta_writer.rs:542,686; writer.rs:184 | n/c | P1-10 |
| F008 | medium | core | delta_pack не проверяет дубли file_id | delta.rs:203-212 | n/c | P0-07 |
| F009 | medium | core | Молчаливое усечение u32 в writer | beta_writer.rs:409-410,434,510 | n/c | P0-09 |
| F010 | medium | core | CDC зависит от env: паника и недетерминизм | dedup.rs:150-189 | n/c | P2-12 |
| F011 | medium | core | UB при ebpf: указатель на перемещаемый reader | beta_reader.rs:485-507 | conf | P2-08 |
| F012 | medium | core | LAST_BLOCK по адресу reader: ABA | beta_reader.rs:169-171,1096-1104 | n/c | P1-15 |
| F013 | medium | core | D6 частично: лимиты разъехались | limits.rs:13; codec.rs:241,292 | n/c | P0-06 |
| F014 | low | core | Header flags: reserved против block_size, усечение u16 | format.rs:11,37,44-50 | n/c | P1-05, P0-05 |
| F015 | low | core | lookup_raw с try_into().unwrap() | manifest.rs:805-937 | n/c | P0-05, P2-03 |
| F016 | medium | core | println!/eprintln! в библиотеке | beta_writer.rs:138-154 и др. | n/c | P2-01 |
| F017 | low | core | Нет типизированных ошибок, anyhow в recovery | format.rs:63; recovery.rs:10 | n/c | P2-02 |
| F018 | medium | core | Тяжёлые зависимости обязательны | nra-core/Cargo.toml:8-45 | n/c | P2-28 |
| F019 | medium | core | beta_reader.rs god-файл 3023 строки | beta_reader.rs | n/c | P2-03 |
| F020 | low | core | Параллельные legacy и Beta* стеки | reader.rs:93-101; lib.rs:133-143 | n/c | P2-22 |
| F021 | low | core | build.rs: паника, rerun-if, unwrap | nra-core/build.rs:9-30 | n/c | P2-08 |
| F022 | low | core | MADV_SEQUENTIAL при random access | beta_reader.rs:203-214 | n/c | P2-27 |
| F023 | info | core | Целевое разбиение на крейты | lib.rs:1-143 | n/c | P3-07, разд. 6 |
| F024 | medium | sec | nra://: HTTP без TLS, подпись опциональна, CRC32 | nra_protocol.rs:193,214,233,270-280 | part | P2-19 |
| F025 | medium | sec | nra://: SSRF, нет лимитов | nra_protocol.rs:20-36,148,207 | n/c | P2-19 |
| F026 | low | sec | Подпись зависит от usize, decode_hex | nra_protocol.rs:89-93,165-174 | n/c | P2-19 |
| F027 | medium | sec | Манифест не аутентифицирован | crypto.rs:6-12; recovery.rs:120-129 | conf | P1-06 |
| F028 | high | sec | CLI unpack: zip-slip | nra-cli/src/main.rs:308-309,672-677 | conf | P0-01 |
| F029 | medium | sec | MCP: запись по любому пути | mcp_server.py:81-100 | part | P1-13 |
| F030 | medium | sec | deploy_and_test.py: пароль, StrictHostKeyChecking | deploy_and_test.py:8,45-50,111-115 | part | P1-11 |
| F031 | medium | sec | deploy_and_test.py выгружает всё дерево | deploy_and_test.py:86-100 | n/c | P1-11 |
| F032 | medium | sec | HF-токен в истории (статус origin) | SECURITY.md:3-5; scratch/* | part | P0-02 |
| F033 | medium | sec | SHM: SIGBUS до ftruncate, неатомарный magic | shm_cache.rs:136-189,220-224 | n/c | P1-15 |
| F034 | medium | sec | SHM: TOCTOU, «рваное» чтение | shm_cache.rs:834-893,646-664 | n/c | P1-15 |
| F035 | low | sec | SHM: busy-loop, угон задач, нет unlink | shm_cache.rs:576-589,898-903 | n/c | P1-15 |
| F036 | medium | sec | SHM ключ по offset, открытый текст | shm_cache.rs:360-363,621-625 | n/c | P1-15 |
| F037 | medium | sec | Holographic fallback подменяет данные | self_healing.rs:55-92 | n/c | P1-14 |
| F038 | low | sec | Нет zeroize, паника на не-ASCII ключе | crypto.rs:163-186 | n/c | P2-21 |
| F039 | medium | sec | Registry: нет auth, перезапись, гонка | nra-registry-server/src/main.rs:102-133 | n/c | P2-18 |
| F040 | medium | sec | GUI: HMAC-секрет в коде | nra-gui/src/license.rs:11,143-149 | n/c | P1-12 |
| F041 | low | sec | FUSE: коллизии, кэш, переполнения | fuse.rs:36,60,189-211 | n/c | P2-20 |
| F042 | low | sec | Recovery: переполнение, аллокация | recovery.rs:163-165,196-199 | n/c | P0-05 |
| F043 | low | sec | pack: symlink и пустые файлы | nra-cli/src/main.rs:222-242,433 | n/c | P0-07 |
| F044 | medium | sec | JIT: слабый ключ кэша, pickle, гонка | jit_converter.py:46-66,93,147-152 | n/c | P2-14 |
| F045 | low | sec | SECURITY.md: нет контакта, неточности | SECURITY.md:9,22,31-38 | n/c | P1-07 |
| F046 | low | sec | HttpRandomAccess/HttpReader: прокси, лимиты | http_stream.rs:26-30,45; http_reader.rs:38 | n/c | P1-19 |
| F047 | info | sec | Случайный nonce без per-archive ключа | crypto.rs:63-91 | n/c | P2-21 |
| F048 | high | cloud | block_window раздаёт блоки всем воркерам | sampler.rs:141-155; pytorch.py:1325-1338 | conf | P1-17 |
| F049 | medium | cloud | Логические блоки ≠ физические | sampler.rs:92-113; beta_writer.rs:222 | conf | P1-17 |
| F050 | medium | cloud | Холодный манифест N+1 | async_reader.rs:76-141; pytorch.py:958,1062 | conf | P2-05 |
| F051 | high | cloud | Prefetch на всю эпоху вымывает кэш | nra-python/src/lib.rs:591-649 | conf | P1-18 |
| F052 | medium | cloud | «LRU» на деле FIFO O(n) | async_reader.rs:282-301,368-387 | conf | P2-04 |
| F053 | medium | cloud | Нет ETag/If-Match, узкий retry | http_stream.rs:39-108 | conf | P1-19 |
| F054 | medium | cloud | Нет коалесинга Range, over-fetch | async_reader.rs:312,404 | n/c | P2-06 |
| F055 | medium | cloud | Нет дискового hot-tier для облака | pytorch.py:1058-1080; metamorphic.py:26-30 | n/c | P2-07 |
| F056 | medium | cloud | Runtime на каждый CloudArchive | nra-python/src/lib.rs:443-455 | n/c | P2-05 |
| F057 | medium | cloud | Abort prefetch не отменяет загрузки | nra-python/src/lib.rs:591-600,626-633 | n/c | P1-18 |
| F058 | medium | cloud | ensure_block_loaded линейный поиск | async_reader.rs:259-270 | n/c | P2-04 |
| F059 | medium | cloud | ebpf не компилируется | ebpf_prefetcher.rs:103-130 | conf | P2-08 |
| F060 | medium | cloud | eBPF-колбэк: висячий указатель | beta_reader.rs:484-507 | conf | P2-08 |
| F061 | high | cloud | Windows-сборка сломана | lib.rs:22-23; shm_cache.rs:102-151; gpu_direct.rs:66-74 | conf | P0-08 |
| F062 | medium | cloud | GPU: CPU-симуляция, cuda не линкуется | gpu_decompress.rs:9-40; gpu_direct.rs:25-43 | n/c | P2-09 |
| F063 | medium | cloud | IoUringReader: pread, блокирует tokio | io_uring_reader.rs:199-215,355-383 | n/c | P2-10 |
| F064 | medium | cloud | AI-prefetcher: Mutex, неограниченная карта | beta_reader.rs:49-79,721-724 | n/c | P2-11 |
| F065 | low | cloud | Метрики RTT и hit/miss искажены | async_reader.rs:392-406; metrics.rs:61-80 | n/c | P1-18 |
| F066 | low | cloud | Blocking reqwest без таймаутов | nra_protocol.rs:184-190; http_reader.rs:20 | n/c | P1-19, P2-19 |
| F067 | medium | cloud | nra-tensor: kvik-rs, &mut на device | nra-tensor/Cargo.toml:15-16; src/lib.rs:251 | n/c | P2-09 |
| F068 | medium | cloud | NRACloudDataset + shuffle=True: global shuffle | pytorch.py:603-687,918-926 | n/c | P1-17 |
| F069 | high | py | Wheels только cp310, нет abi3 | publish.yml:36,75; pyproject.toml:12 | conf | P1-01 |
| F070 | high | py | HEAD не проходит clippy (build.rs) | nra-core/build.rs:12; ci.yml:40 | conf | P0-03 |
| F071 | medium | py | NRADistributedSampler ZeroDivisionError | pytorch_ddp.py:102,111-116 | conf | P1-16 |
| F072 | medium | py | shard(world_size=0) паника через FFI | nra-python/src/lib.rs:719-721 | n/c | P1-16 |
| F073 | medium | py | Все ошибки чтения → KeyError | nra-python/src/lib.rs:175,201,214,246,259 | n/c | P2-02 |
| F074 | medium | py | Pure-Python fallback не читает Rust-архивы | pure_python_reader.py:108,123,231-237 | part | P2-13 |
| F075 | medium | py | PurePythonBetaWriter не сортирует id | pure_python_reader.py:386-412 | n/c | P2-13 |
| F076 | medium | py | read_file_holographic не работает на v6 | nra-python/src/lib.rs:285-295 | n/c | P2-13 |
| F077 | medium | py | warnings.warn(RuntimeError) → TypeError | jit_converter.py:128 | n/c | P2-14 |
| F078 | medium | py | 10 тестов вне CI, 4 падают | nra-python/test_*.py; ci.yml:77 | n/c | P2-15 |
| F079 | medium | py | Clippy nra-python: 63 ошибки | ci.yml:40; nra-python/src/lib.rs | n/c | P2-15 |
| F080 | medium | py | I/O без освобождения GIL | nra-python/src/lib.rs:91-110,365-383 | n/c | P2-16 |
| F081 | low | py | Библиотека печатает в stdout/stderr | beta_reader.rs:1930,2391; beta_writer.rs:353 | n/c | P2-01 |
| F082 | low | py | Побочные эффекты импорта | pytorch.py:22,24-31 | n/c | P2-15 |
| F083 | low | py | Нет stubs и __version__ | nra_datasets/__init__.pyi; lib.rs:1322-1342 | n/c | P2-17, P1-04 |
| F084 | low | py | except Exception: pass | pytorch.py:42,265-273,496 | n/c | P2-15 |
| F085 | low | py | pyflakes: 79 замечаний | threaded_loader.py; jit_converter.py | n/c | P2-15 |
| F086 | info | py | Нативные объекты не pickle | pytorch.py:570-590 | n/c | P2-17 |
| F087 | low | py | Временный CloudArchive, unwrap Mutex | pytorch.py:660,958; lib.rs:600,658 | n/c | P2-05 |
| F088 | info | py | Рабочее дерево зелёное, но не закоммичено | /tmp/nra-audit/test.txt | n/c | P0-03 |
| F089 | critical | cli | Zip-slip: convert и unpack-beta | nra-cli/src/converter.rs:73,102; main.rs:672,308 | conf | P0-01 |
| F090 | medium | cli | pack идёт по symlink | nra-cli/src/main.rs:222-242 | conf | P0-07 |
| F091 | high | cli | Нечитаемые файлы сохраняются пустыми | nra-cli/src/main.rs:433,770 | conf | P0-07 |
| F092 | medium | cli | check-beta и push: exit 0 при ошибке | nra-cli/src/main.rs:554-562,856-865 | conf | P1-08 |
| F093 | medium | cli | verify-beta не проверяет BLAKE3 | nra-cli/src/main.rs:174,920-936 | n/c | P1-08 |
| F094 | medium | cli | Legacy unpack падает на подкаталогах | nra-cli/src/main.rs:306-311 | n/c | P2-22 |
| F095 | medium | cli | append не рекурсивен, дубли id | nra-cli/src/main.rs:765-774 | n/c | P0-07 |
| F096 | medium | cli | push оставляет tar, не стримит | nra-cli/src/main.rs:838-863 | n/c | P2-22 |
| F097 | medium | cli | convert теряет метаданные, RAM | converter.rs:67-111 | n/c | P2-22 |
| F098 | low | cli | gzip регистрозависим | converter.rs:36-38,57-58 | n/c | P2-22 |
| F099 | low | cli | Пустые архивы: несогласованность | converter.rs:46-50; main.rs:393-397 | n/c | P2-22 |
| F100 | medium | cli | Нет --json, валидации, --force | nra-cli/src/main.rs:66-126 | n/c | P2-22 |
| F101 | low | cli | Непоследовательные подкоманды | nra-cli/src/main.rs:16-220 | n/c | P2-22 |
| F102 | medium | cli | cargo install nra-cli не работает | README.md:252 | n/c | P1-02 |
| F103 | medium | cli | Registry: нет auth, CWD, перезапись | nra-registry-server/src/main.rs:126-133,250-258 | conf | P2-18 |
| F104 | medium | cli | Registry: гонка очистки, partial отдаётся | nra-registry-server/src/main.rs:98-100,132-146 | n/c | P2-18 |
| F105 | low | cli | Registry: 10 ГиБ против 512 МиБ, нет тестов | nra-registry-server/src/main.rs:19-23 | n/c | P2-18 |
| F106 | medium | cli | HttpRandomAccess: no_proxy, retry, overflow | http_stream.rs:26-30,45,73-87 | n/c | P1-19 |
| F107 | low | cli | Устаревший HttpReader, лишние зависимости | nra-registry/src/lib.rs:1-3; Cargo.toml:10-13 | n/c | P1-19 |
| F108 | medium | cli | nra-tensor мёртвый, небезопасный | nra-tensor/src/lib.rs:169-173,251 | n/c | P2-09 |
| F109 | medium | cli | GUI: секрет и traversal | nra-gui/src/license.rs:9-11; main.rs:615 | part | P0-01, P1-12 |
| F110 | medium | cli | bench_tool: некорректная методология | bench_tool/src/main.rs:60-135 | n/c | P2-23 |
| F111 | medium | cli | benchmark_v4: абсолютный путь, «УСПЕШНО» | benchmark_v4_hypotheses.rs:88,210-240 | n/c | P2-23 |
| F112 | medium | cli | Нет тестов CLI и сервера | nra-cli/; benches/ | n/c | P1-09 |
| F113 | critical | ci | HF-токен в тегах v2.5.0/v2.6.0 | scratch/*.py @63cb53a; SECURITY.md:3-5 | part | P0-02 |
| F114 | medium | ci | 193 МБ шрифтов в локальной истории | .fonts, .fonts_clean | conf | P0-02 |
| F115 | medium | ci | Radar GIF раздули историю | docs/assets/radar*.gif | n/c | P2-25 |
| F116 | medium | ci | Quickstart: food-101.nra 404 | README.md:24,152,224 | part | P1-02 |
| F117 | high | ci | PyPI 1.0.2: один wheel | pypi.org/project/nra/1.0.2 | conf | P1-01 |
| F118 | high | ci | Wheels cp310, нет abi3 | publish.yml:12,36,56,75 | conf | P1-01 |
| F119 | medium | ci | Старые workflow на origin без гейта | publish.yml; ci.yml:36-40 | conf | P0-04 |
| F120 | medium | ci | PyPI через API-токен, не OIDC | publish.yml:117-123 | n/c | P1-21 |
| F121 | medium | ci | Actions без SHA-пиннинга, нет dependabot | .github/workflows/*.yml | n/c | P1-21 |
| F122 | medium | ci | Нет cargo-deny, MSRV, toolchain | Cargo.toml:14-16 | n/c | P1-21 |
| F123 | low | ci | git diff --check ничего не проверяет | ci.yml:33-34 | n/c | P2-24 |
| F124 | medium | ci | Rust CI только на Linux, aarch64 не тестируется | ci.yml:14-16; build_test.yml:32-51 | n/c | P1-20 |
| F125 | low | ci | Дублирование workflow | build_test.yml; publish/release/sync_hf.yml | n/c | P2-24 |
| F126 | medium | ci | Нет проверки «тег == версия» | Cargo.toml:14; __init__.py:14 | n/c | P1-04 |
| F127 | medium | ci | release.yml: Windows+fuse, нет checksum | release.yml:17-41 | n/c | P1-20 |
| F128 | medium | ci | Нет защиты main, PVR выключен | GitHub settings | n/c | P1-21 |
| F129 | medium | ci | SECURITY.md: плейсхолдер, записка об утечке | SECURITY.md:3-5 | n/c | P1-07, P0-02 |
| F130 | medium | ci | Мусор в git: дубли README, scratch, ai_rules | корень репозитория | n/c | P2-25 |
| F131 | medium | ci | .env.server с паролем не в .gitignore | deploy_and_test.py:25-60 | n/c | P1-11 |
| F132 | medium | ci | 9 локальных тегов, README «Released» | README.md:8,261-266; CHANGELOG.md | n/c | P1-04 |
| F133 | low | ci | Устаревший PR #1, расхождение веток | github PR #1 | n/c | P2-24 |
| F134 | low | ci | Неполные метаданные pyproject | nra-python/pyproject.toml:9-38 | n/c | P2-24 |
| F135 | low | ci | sync_hf: dispatch не работает | sync_hf.yml:7,15-18 | n/c | P2-24 |
| F136 | info | ci | Нет явных permissions | ci.yml, build_test.yml, sync_hf.yml | n/c | P2-24 |
| F137 | high | docs | Hero-пример: food-101.nra 404 | README.md:24,152,224; README_RU.md:138 | conf | P1-02 |
| F138 | high | docs | NRAMapDataset с URL падает | README.md:148-152; pytorch.py:153-156 | conf | P1-02 |
| F139 | medium | docs | cargo install nra-cli: нет крейта | README.md:252; README_RU.md:217 | conf | P1-02 |
| F140 | medium | docs | FPS-метрики против канона | README.md:97-102 | conf | P1-03 |
| F141 | medium | docs | «10-40 sec» против 30–357 с | README.md:40 | conf | P1-03 |
| F142 | medium | docs | «B+ Tree» нет в коде | README.md:37,54,63,189 | part | P1-03 |
| F143 | medium | docs | Ссылка на несуществующий отчёт | README.md:86,95,103,111 | conf | P1-03 |
| F144 | medium | docs | Упаковка 3.3 с против 38 с без артефактов | README.md:46-54 | n/c | P1-03 |
| F145 | medium | docs | «150ms», «4-8x», «80%» без источника | README.md:25,38,239 | n/c | P1-03 |
| F146 | medium | docs | Несправедливые таблицы сравнения | README.md:34-40,60-66 | n/c | P1-03 |
| F147 | medium | docs | Roadmap v2.x «Released» | README.md:261-266 | n/c | P1-04 |
| F148 | high | docs | Спецификация описывает несуществующий формат | docs/specs/specification_v1.md:21-60 | conf | P1-05 |
| F149 | medium | docs | 438 битых ссылок | docs/NRA_ADR_PHASE0/1/2 и др. | n/c | P2-26 |
| F150 | medium | docs | README ведёт на superseded handoff | README.md:274-280 | n/c | P2-26 |
| F151 | medium | docs | Паритет RU/EN нарушен | README.md; README_RU.md | n/c | P2-26 |
| F152 | low | docs | Дубликаты «* 2», assets_old | docs/assets, docs/assets_old | n/c | P2-25 |
| F153 | medium | docs | docs/: 31 файл без индекса | docs/ | n/c | P2-26, разд. 7 |
| F154 | low | docs | ai_rules.md устарел | ai_rules.md:3,382-432 | n/c | P2-25 |
| F155 | low | docs | CONTRIBUTING неполон | CONTRIBUTING.md:44-60 | n/c | P2-26 |
| F156 | low | docs | Противоречивая Mermaid-диаграмма | README.md:182-195 | n/c | P1-03 |
| F157 | medium | docs | PyPI 1.0.2 без nra_datasets.pytorch (гипотеза) | README.md:125-141 | n/c | P1-02 |
| F158 | info | docs | README как короткая честная витрина | README.md | n/c | P1-03 |
| F159 | medium | strat | УТП README ложно для HF и LitData | README.md:38,39,64,65 | part | P1-03 |
| F160 | medium | strat | Отличие существует только как комбинация | README.md:42 | unver | P3-01 |
| F161 | high | strat | Манифест и хэши чанков не шифруются | beta_writer.rs:442,466; dedup.rs:118 | conf | P1-06 |
| F162 | medium | strat | Scope creep: около 2.9K строк экспериментов | nra-core/Cargo.toml:10-14; lib.rs:94-109 | conf | P3-07 |
| F163 | medium | strat | Нулевая тяга, рассинхрон публикаций | github, pypi | conf | P3-10 |
| F164 | medium | strat | Конфликт имени и расширения .nra | README.md:2 | n/c | P3-08 |
| F165 | medium | strat | TTFB и over-fetch бьют по клину | ПЛАН_v2x.md:544; beta_writer.rs:222 | part | P3-02 |
| F166 | medium | strat | Нет object_store и fsspec | nra-core/Cargo.toml:36; async_reader.rs:26 | n/c | P3-04 |
| F167 | medium | strat | Интеграции размазаны | nra_datasets/*.py; hf_adapter.py:103 | n/c | P3-05 |
| F168 | medium | strat | Phase 2 harness ничего не сравнивает | HANDOFF 09-24:36; bench/harvest/adapters | conf | P3-02 |
| F169 | medium | strat | Нет явного клина | VISION:22; ROADMAP | n/c | P3-01 |
| F170 | medium | strat | Зашифрованный delta заблокирован | delta.rs:70 | n/c | P3-06 |
| F171 | medium | strat | Платный GUI с HMAC-секретом | nra-gui/src/license.rs:11,19-25 | n/c | P1-12 |
| F172 | medium | strat | Формат не специфицирован для сторонних реализаций | docs/specs | n/c | P1-05 |
| F173 | low | strat | Seekable zstd как совместимый слой | beta_writer.rs:222; crypto.rs:4 | n/c | P3-09 |
| F174 | medium | strat | Нет числовых kill criteria | NRA_ROADMAP_2026-09-21.md | n/c | P3-03 |
| F175 | low | strat | Встроиться в хабы вместо nra:// и registry | nra_protocol.rs:10 | n/c | P3-05, P2-19 |
| F176 | low | strat | DALI — партнёр; GPU-путь дублирует экосистему | gpu_decompress.rs; gpu_direct.rs | n/c | P2-09 |

**Итого:** 177 находок.
- По severity: critical 2, high 15, medium 115, low 39, info 6.
- По verdict: confirmed 39, partially 13, unverifiable 1, not-checked 124.
- После слияния дублей получилось 68 пунктов плана: P0 — 9, P1 — 21, P2 — 28, P3 — 10.

---

## Приложение B. Опровергнутые находки, ограничения проверки

### B.1 Полностью опровергнутые находки

Нет (REFUTED: []).

### B.2 Утверждения, частично опровергнутые или скорректированные при верификации

| ID | Скорректированное утверждение | Результат проверки |
|---|---|---|
| F109 | `unwrap` на `nra-gui/src/main.rs:540` | Опровергнуто. `start_pack` вызывается только из `.add_enabled(ready, …)` (`main.rs:335-341`). Секрет и traversal подтверждены |
| F074 | Проверка версии заголовка `version == 0 or version > 3` как дефект | Опровергнуто: `format.rs:2` `FORMAT_VERSION=3`, в Rust та же проверка (`format.rs:68`). Основной дефект подтверждён |
| F142 | «O(1) random access» ложно | Частично опровергнуто: `HashMap<String, usize>` даёт O(1) в среднем (для flat используется O(log n)). Ложным остаётся только «B+ Tree» |
| F032 | «Статус публикации токена в origin не проверен» | Устарело. Проверено: коммиты с токеном не являются предками origin main и dev, теги v2.x на remote отсутствуют |
| F003 | OOM 4 ГиБ на блок | Риск ниже: `vec![0; n]` использует calloc с ленивыми страницами, RSS ограничен реально распакованным объёмом. Порядок проверки всё равно неверен |
| F006 | Архив теряется при сбое delta | Схема append-only: старый заголовок остаётся валидным. Реальный риск — порядок сброса без fsync-барьера. Понижено до medium |
| F119 | Любой тег запустит старый workflow | Уточнено: GitHub берёт workflow из коммита тега. Старый путь срабатывает для тегов на старых коммитах. Строки `publish.yml:98-110` относятся к рабочей копии |
| F116 / F137 | 404 food-101.nra | F116 не перепроверял (WebFetch заблокирован), F137 перепроверил через curl: 404 подтверждён |
| F165 | TTFB 30–357 с и over-fetch 6x актуальны сейчас | Не доказано для текущего кода (адаптивный блок, CloudArchive). Проект запрещает перемерять вне harness. Актуален over-fetch около 80x при минимальном блоке 256 KiB на мелких сэмплах |
| F024 | Поверхность атаки nra:// | Внутри проекта модуль не используется (только реэкспорт `lib.rs:136`), риск есть лишь у сторонних потребителей. Понижено до medium |
| F029, F030 | Серьёзность | MCP — локальный stdio-сервер, запись по пути — его заявленная функция. `.env.server` сейчас отсутствует, утечки не было |
| F113 | Самостоятельная верификация | `git grep` по секрету заблокирован auto mode. Подтверждение получено через SECURITY.md:5, `git cat-file -t 63cb53a` и F032 |
| F159, F160 | Внешние факты о конкурентах (Xet, LitData Fernet, Lance Blob V2, arXiv 2609.16731, wids) | Не перепроверялись из-за лимита запросов. F160 помечен unverifiable. До публичного использования нужна проверка (P3-01) |

### B.3 Ограничения аудита

- **Неполные области:** [].
- **Независимая проверка:** находки уровня medium и low её не проходили, кроме тех, у которых в Приложении A указан verdict `conf`, `part` или `unver`. Для остальных (`n/c`) выводы основаны на статическом чтении кода отдельной областью. Перед исправлением каждую нужно воспроизвести тестом (DoD соответствующего пункта).
- **security-crypto:** на первом проходе Bash был заблокирован классификатором auto mode. Скан секретов и статус origin позже проверены в рамках F032 и F113. `git log --all -- nra-gui/src/license.rs` не выполнялся (см. P1-12, шаг 1). Файл `docs/HANDOFF_NEXT_2026-09-24.md` по указанному пути не найден, канон — `docs/NRA_HANDOFF_NEXT_2026-09-24.md`.
- **cloud-perf:** ничего не компилировалось, в том числе сборка под Windows и `--features ebpf`. Выводы F061 и F059 сделаны по коду и содержимому libc.
- **cli-server-tools:** практические воспроизведения выполнены на `target/release/nra-cli` 2.7.0. F000 воспроизведён бинарником от 21.09 (логика совпадает с текущим исходником).
- **Внешнее состояние** (GitHub, PyPI, HF, crates.io) снято на 2026-09-30 и может измениться.
