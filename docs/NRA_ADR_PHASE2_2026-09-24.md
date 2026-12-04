# ADR Phase 2 — Локальный reproducible benchmark HARVEST

- Status: Accepted
- Date: 2026-09-24
- Scope: решения и implementation spec первого локального среза. Production-код в этом документе не пишется и не применяется.
- Canon: [`NRA_HANDOFF_NEXT_2026-09-21.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-21.md), [`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md), [`NRA_ADR_PHASE0_2026-09-21.md`](nra/docs/NRA_ADR_PHASE0_2026-09-21.md), [`NRA_ADR_PHASE1_2026-09-21.md`](nra/docs/NRA_ADR_PHASE1_2026-09-21.md), [`NRA_TOOLBOX_DECISIONS_2026-09-21.md`](nra/docs/NRA_TOOLBOX_DECISIONS_2026-09-21.md)
- Worktree: `nra/`, ветка `main`. HEAD по [`packed-refs`](nra/.git/packed-refs:4): `63cb53a657957ece60b2c4a37c2bf136cf566850`. [`HEAD`](nra/.git/HEAD:1) указывает на `refs/heads/main`.
- Source SemVer: **2.7.0, unpublished** ([`workspace.package.version`](nra/Cargo.toml:14)). Этот ADR не является релизом 2.7.0.

Porcelain `git status` здесь не снимался: shell архитектору недоступен. Чистота дерева не утверждается. Прогон harness обязан записать porcelain сам и при любом dirty выставить `comparable: false`.

Исторические отчёты, whitepaper, HF cards и [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md) не переписывать.

## Context

Phase 2 в roadmap — сравнение на одинаковых данных и режимах шифрования ([`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md:52)). DoD handoff — TTFB, cold/warm p95, bytes/sample, steps/s, egress USD; FPS не KPI; нет артефактов — нет утверждения ([`NRA_HANDOFF_NEXT_2026-09-21.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-21.md:47)).

| Факт | Evidence |
| --- | --- |
| Phase 2 ADR до этого файла не было | поиск `NRA_ADR_PHASE2` по [`nra/docs`](nra/docs) — 0 файлов |
| Header не двигается | [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2) = 3, [`HEADER_SIZE`](nra/nra-core/src/format.rs:3) = 32 |
| Обычное чтение строгое | [`BetaArchive.read_file`](nra/nra-python/src/lib.rs:166) → [`BetaReader::read_file`](nra/nra-core/src/beta_reader.rs:517); holographic opt-in запрещён на этом пути |
| Запись корпуса уже есть в колесе | [`BetaWriter::new`](nra/nra-core/src/beta_writer.rs:43), [`add_file`](nra/nra-core/src/beta_writer.rs:118), [`save`](nra/nra-core/src/beta_writer.rs:157); Python: [`set_encryption_key`](nra/nra-python/src/lib.rs:1061), [`add_file`](nra/nra-python/src/lib.rs:1088), [`save`](nra/nra-python/src/lib.rs:1101) |
| Дефолт writer, не ручка harness | [`codec = Zstd`](nra/nra-core/src/beta_writer.rs:49), [`zstd_level = 3`](nra/nra-core/src/beta_writer.rs:50), [`raw_mode = false`](nra/nra-core/src/beta_writer.rs:53), [`varint_manifest = false`](nra/nra-core/src/beta_writer.rs:54). Python API не задаёт solid block size |
| Ключ чтения | [`BetaArchive.set_decryption_key`](nra/nra-python/src/lib.rs:395) |
| Encrypted delta не путь бенчмарка | [`delta_pack`](nra/nra-core/src/delta.rs:70) возвращает `InvalidInput` до записи |
| CI-гейт уже зафиксирован | [`ci.yml`](nra/.github/workflows/ci.yml:37) fmt, [`clippy`](nra/.github/workflows/ci.yml:40) без `--all-features` и без `nra-python`, [`cargo test`](nra/.github/workflows/ci.yml:43), [`compileall`](nra/.github/workflows/ci.yml:72), [`pytest`](nra/.github/workflows/ci.yml:77) только `nra-python/tests` |
| Каталог `nra_benchmark/` у родителя worktree пуст | list: файлов нет |
| Старые скрипты не контракт Phase 2 | [`scripts/benchmarks/honest_benchmark.py`](nra/scripts/benchmarks/honest_benchmark.py:1), [`adapters.py`](nra/scripts/benchmarks/adapters.py:1) (это PyTorch/TF/HF обёртки, не матрица конкурентов), [`pack_competitors.py`](nra/scripts/benchmarks/pack_competitors.py:1), [`bench_tool`](nra/bench_tool/src/main.rs:11) (случайные байты). Их не импортировать и не «дотягивать» до этого ADR |

Честные исторические ограничения — цитата, не новый замер и не число этого среза. Источник: [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md:544).

- Global shuffle и фиксированные блоки 4 MiB дают over-fetch целого блока (в том тексте: CIFAR-10 623.5 MB NRA против 106.3 MB WebDataset).
- Холодный облачный манифест/индекс: 30–150 с, до 357 с на Imagenette; WebDataset в том тексте поднимается за 2–3 с.
- Imagenette ~530 MB: LRU по кэшу блоков даёт ~6.5 GB лишнего egress.
- Последовательный JPEG на локальной RTX 5090: NRA в том тексте медленнее WebDataset. FPS оттуда (в том числе ~34 600) в артефакты Phase 2 не копировать и не продавать.

Готового корпуса CIFAR/Imagenette в дереве нет (`cifar10_raw/` в [`.gitignore`](nra/.gitignore:37)). Не выдумывать эти файлы и не скачивать их в первом срезе.

Toolbox: vLLM — потребитель бенчмарка, не зависимость runtime ([`NRA_TOOLBOX_DECISIONS_2026-09-21.md`](nra/docs/NRA_TOOLBOX_DECISIONS_2026-09-21.md:7)). megfile — только опциональный cloud FS-адаптер ([строка 8](nra/docs/NRA_TOOLBOX_DECISIONS_2026-09-21.md:8)), в первом срезе не используется. Ссылки на форматы конкурентов — тот же файл, строки 23–27; код конкурентов в репозиторий не вендорить.

---

## 1. Scope / non-goals

**Choice:** первый срез — локальный harness `local-fixture-v1`. Он доказывает одинаковые байты на фикстуре, пишет сырые артефакты и умеет пропустить отсутствующего конкурента. Он не объявляет победу и не закрывает exit gate Phase 2 из roadmap.

Входит:

- один детерминированный корпус, записанный на диск до упаковки;
- режимы `plain` и `aes-256-gcm` как ось матрицы, а не как повод сравнить шифрованный NRA с открытым конкурентом;
- адаптер NRA обязателен; шесть конкурентов опциональны;
- схема метрик, каталог артефактов, локальный прогон без сети.

Не входит (non-goals):

- релиз, тег, push, PyPI, GitHub Release, HF sync, `vars.NRA_PUBLISH`, revoke токена, запись в Obsidian;
- смена [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2), [`HEADER_SIZE`](nra/nra-core/src/format.rs:3), manifest magic, block-group layout;
- GPU/GDS, FUSE, eBPF, MCP, GUI, Poincaré-as-product, Registry;
- `--all-features`; включение `nra-python` в `cargo clippy` / `cargo test`;
- правка [`nra-core`](nra/nra-core), [`nra-python/src`](nra/nra-python/src), [`bench_tool`](nra/bench_tool), [`scripts/benchmarks`](nra/scripts/benchmarks), [`ci.yml`](nra/.github/workflows/ci.yml);
- облачный egress, цена в USD как измерение, megfile, vLLM, учебный шаг PyTorch;
- FPS как поле, подпись графика или маркетинговая фраза;
- утверждение «NRA выигрывает». `win_claimed` в этом срезе всегда `false`. Exit gate roadmap (победа на стоимости или random-access без потери throughput и целостности) этим срезом не закрывается;
- переписывание исторических чисел.

Если реализация упирается в смену формата — остановиться. Обход через новый magic, другой header или «временный» v3 layout запрещён.

---

## 2. Workload и контракт одинаковых данных

**Choice:** корпус `harvest-fixture-v1` порождается кодом harness и сверяется по SHA-256. Читатель обязан вернуть те же байты. Подставлять нули, пустой `bytes` или `unwrap_or_default` запрещено — это провал идентичности, не образец.

### Корпус

32 образца. Идентификатор `s00`…`s31` (два знака). Для индекса `i` от 0 до 31 полезная нагрузка:

```text
b"NRA-FIXTURE-v1\n" || i.to_bytes(4, "little") || bytes([i % 251]) * (64 + i)
```

Этого набора в дереве сейчас нет: его создаёт прогон, по одному файлу на образец, имя файла = `sample_id`, каталог внутри run. Не CIFAR, не `torch.randn`, не алфавитный RNG из [`bench_tool`](nra/bench_tool/src/main.rs:24).

Канонический манифест корпуса (до упаковки), порядок строк по `sample_id`:

- `sample_id`, `size` (длина payload), `sha256` (hex, нижний регистр);
- `corpus_digest` = SHA-256 от склейки строк `sample_id || "\0" || sha256 || "\n"`.

Алгоритм stdlib `hashlib.sha256`. Новый crate и новый pip-пакет ради хэша не добавлять. Это проверка идентичности прогона, не криптографическая защита архива.

### Упаковка NRA

Только [`nra.BetaWriter`](nra/nra-python/src/lib.rs:1025) и [`nra.BetaArchive`](nra/nra-python/src/lib.rs:140). Не [`Archive`](nra/nra-python/src/lib.rs:57) (`NraReader`), не [`delta_pack`](nra/nra-python/src/lib.rs:1230), не [`read_file_holographic`](nra/nra-python/src/lib.rs:267).

Запрещено вызывать `set_raw_mode`, `set_varint_manifest`, `set_codec`, `set_zstd_level`, `train_dictionary`, `set_hot_files`. Остаются дефолты writer. Solid block size — внутренность [`BetaWriter::save`](nra/nra-core/src/beta_writer.rs:157); harness её не подстраивает и не трактует как закрытие over-fetch из [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md:546).

После `save` адаптер читает первые байты контейнера, не переписывая их:

- байты `0..4` равны `NRA\0`;
- `u16` little-endian по смещению 4 равен 3;
- длина файла ≥ 32.

Иначе `failed` / `format_guard`. Это сторож от случайного ухода формата, не парсер и не повод менять [`NraHeader`](nra/nra-core/src/format.rs:17).

### Режимы шифрования

| `encryption_mode` | NRA | Конкурент |
| --- | --- | --- |
| `plain` | ключ не ставить | упаковать те же plaintext-файлы своим контейнером |
| `aes-256-gcm` | [`set_encryption_key`](nra/nra-python/src/lib.rs:1061) фикстурным ключом; чтение через [`set_decryption_key`](nra/nra-python/src/lib.rs:395) | нет того же AES-GCM контейнера → `skipped` / `encryption_unsupported`, не самодельный шифр поверх чужого формата |

Фикстурный ключ — 32 байта `0x42`, только для этого корпуса, не секрет продукта. В Python передать объект, который уже принимает связывание `[u8; 32]` (bytes или список из 32 чисел). Сигнатуру PyO3 не менять.

Проверка, что режим включён: в `aes-256-gcm` [`read_file`](nra/nra-python/src/lib.rs:166) без ключа обязан завершиться ошибкой (`PermissionDenied` на пути [`beta_reader`](nra/nra-core/src/beta_reader.rs:1207)). Успех без ключа → `failed` / `encryption_not_applied`. В `plain` чтение без ключа обязано вернуть исходные байты.

Сравнивать в одной строке разные `encryption_mode` запрещено. Ранжирование «шифрованный NRA против открытого WebDataset» не строить.

### Доказательство одинаковых байт

Для каждой ячейки со `status: ok`:

1. Множество прочитанных `sample_id` равно множеству корпуса.
2. SHA-256 каждого ответа равен манифесту.
3. Лишний или пропущенный id, другая длина, другой хэш → `failed` / `identity_mismatch`. Дырку не заполнять.

`payload_bytes_per_sample` в удачной ячейке равен среднему `size` корпуса (для этого корпуса среднее однозначно считается из формулы). Иначе ячейка невалидна.

### Проходы

Один процесс, без сброса дискового кэша и без `purge`. Это не disk-cold. Поле `cache_scope` всегда `process`.

| `pattern` | Порядок id |
| --- | --- |
| `sequential` | `s00`…`s31` |
| `pinned_access` | индексы ниже, затем `s{index:02d}` |

Закреплённая перестановка индексов `0..31` (каждый один раз):

```text
31, 0, 15, 7, 23, 3, 19, 11, 27, 5, 21, 9, 25, 1, 17, 13, 29, 4, 20, 8, 24, 2, 18, 10, 26, 6, 22, 12, 28, 14, 30, 16
```

| `pass` | Смысл |
| --- | --- |
| `cold` | новый `open` после упаковки, один обход pattern |
| `warm` | второй обход того же объекта, без повторного `open` и без повторной упаковки |

Повторов сверх этой пары нет (`repeats` не вводить). p95 считается по 32 латентностям прохода, не по серии прогонов.

`open_s` — только `adapter.open`. `ttfb_s` — только первая `read_sample` этого прохода (чтение + SHA-256), после того как `open` уже вернулся. Прятать инициализацию внутрь TTFB запрещено: исторические 30–150 с относятся к открытию индекса и должны быть видны в `open_s`, когда такой прогон вообще появится. В этом срезе облако не измеряется.

---

## 3. Контракт адаптера: skip и fail

**Choice:** конкурент, которого нет в окружении, пропускается. Конкурент, который установился и соврал байтами или бросил исключение, роняет прогон. NRA пропустить нельзя.

Идентификаторы и импорты (пакеты не ставить из CI и не дописывать в [`pyproject.toml`](nra/nra-python/pyproject.toml:22)):

| `adapter` | Импорт | Обязательность |
| --- | --- | --- |
| `nra` | `nra` (колесо worktree) | обязателен |
| `webdataset` | `webdataset` | опционален |
| `wids` | `wids` | опционален |
| `mosaic_mds` | `streaming` | опционален |
| `litdata` | `litdata` | опционален |
| `ffcv` | `ffcv` | опционален |
| `lance` | `lance` | опционален |

Имя модуля не угадывать вторым вариантом. Не импортировался — skip с текстом попытки в `skip_reason`. Поведенческий контракт присутствующей библиотеки: упаковать те же plaintext-файлы и прочитать те же байты по `sample_id`. Сигнатуры чужих writer-ов в этом ADR не фиксируются.

| Условие | `status` | `skip_reason` / `error` | Код выхода harness |
| --- | --- | --- | --- |
| `import nra` не удался, pack/read NRA бросил, format guard, identity, aes читается без ключа | `failed` | код причины | 1 |
| `ImportError` / `ModuleNotFoundError` опционального адаптера | `skipped` | `dependency_missing` | 0, если NRA оба режима `ok` |
| опциональный адаптер не умеет `aes-256-gcm` | `skipped` | `encryption_unsupported` | 0 при зелёном NRA |
| библиотека есть, но identity не сошлась | `failed` | `identity_mismatch` | 1 |
| библиотека есть, иное исключение pack/read | `failed` | текст исключения | 1 |
| локальный срез, egress не мерили | поле `egress_usd: null` | `egress_status: not_measured` | не ошибка |

Все опциональные адаптеры могут быть `skipped`. Это успешный первый срез, если обе ячейки NRA (`plain` и `aes-256-gcm`) на обоих pattern и обоих pass имеют `status: ok` и `identity_ok: true`.

Флаг «требовать конкурента» в первый срез не добавлять. Сеть, `pip install` из harness и fallback на другой формат запрещены.

---

## 4. Схема метрик (JSON)

**Choice:** одна строка JSON на ячейку `(adapter, encryption_mode, pattern, pass)`. Ключи фиксированы. Неизвестное измерение — JSON `null` плюс статус, не ноль и не пропуск ключа. Ноль egress означал бы «трафик бесплатный», это ложное утверждение.

Обязательные ключи строки `runs.jsonl`:

| Ключ | Тип | Правило |
| --- | --- | --- |
| `schema_version` | `1` | иначе файл невалиден |
| `slice` | `"local-fixture-v1"` | |
| `run_id` | string | общий на каталог прогона |
| `adapter` | string | таблица §3 |
| `encryption_mode` | `plain` \| `aes-256-gcm` | |
| `pattern` | `sequential` \| `pinned_access` | |
| `pass` | `cold` \| `warm` | |
| `cache_scope` | `process` | disk-cold не заявлять |
| `status` | `ok` \| `skipped` \| `failed` | |
| `skip_reason` | string \| null | null, если не skip |
| `error` | string \| null | null, если не fail |
| `open_s` | number \| null | null при skip/fail до open |
| `ttfb_s` | number \| null | секунды, `time.perf_counter` |
| `p95_s` | number \| null | см. формулу |
| `p95_stable` | bool | `false` при `n_samples < 20`; на этой фикстуре `n = 32`, всё равно `false` — порядок одной статистики, не повод для победы |
| `bytes_per_sample` | number \| null | размер контейнера в байтах / `n_samples`; для каталога — сумма файлов упаковки |
| `payload_bytes_per_sample` | number \| null | среднее `len` возвращённых байт; при `ok` равно корпусу |
| `steps_per_s` | number \| null | `n_samples / wall_s` всего прохода, включая SHA-256 |
| `step_definition` | `"read_and_verify"` | другое значение в этом срезе запрещено |
| `egress_usd` | null | число запрещено |
| `egress_status` | `"not_measured"` | |
| `n_samples` | `32` при `ok` | |
| `identity_ok` | bool | `true` только при полной сверке §2 |
| `rss_bytes` | null | в этом срезе не собирать |
| `cpu_user_s` | null | в этом срезе не собирать |
| `cpu_system_s` | null | в этом срезе не собирать |

p95, nearest-rank, целая арифметика: `rank = (95 * n + 99) // 100` (1-based), индекс `rank - 1` в латентностях, отсортированных по возрастанию. Для `n = 32` индекс `30`.

`steps_per_s` — не FPS и не шаг обучения. В отчёте не подписывать его как FPS, images/s или throughput кадров. Учебный forward/backward — не этот срез (Phase 3 / пилот).

Запрещённые ключи в любом JSON этого среза: `fps`, `images_per_s`, `images_per_second`, `throughput_fps`, `marketed_speedup`, `win`. Валидатор отклоняет файл, если ключ встретился на любом уровне.

`summary.json`:

```json
{
  "schema_version": 1,
  "slice": "local-fixture-v1",
  "win_claimed": false,
  "comparable": false,
  "commit": "<full HEAD or null>",
  "dirty": true,
  "command": "<argv>",
  "corpus_digest": "<hex>",
  "runs_file": "runs.jsonl"
}
```

`win_claimed: true` запрещён. `comparable: true` разрешён только если `dirty` ложен, `commit` — полные 40 hex, обе NRA-моды зелёные, валидатор молчит. Грязное дерево может писать артефакты, но `comparable` остаётся `false`, и чисел из такого каталога в README/whitepaper переносить нельзя.

---

## 5. Каталог артефактов

**Choice:** сырой вывод только на диск прогона. Нет каталога — нет утверждения. Каталог не коммитить.

Корень: `bench/harvest/artifacts/<run_id>/`. `run_id` = UTC `YYYYMMDDTHHMMSSZ` + `-` + первые 12 hex HEAD, либо `nogit`, если git не ответил (тогда ещё и выход 1).

| Файл | Содержимое |
| --- | --- |
| `command.txt` | одна строка: точный argv |
| `git.json` | `commit`, `dirty`, текст `git status --porcelain`, `git rev-parse HEAD` |
| `hardware.json` | только `platform.platform()`, `platform.python_version()`, `platform.machine()`; GPU не выдумывать |
| `corpus_manifest.json` | 32 записи + `corpus_digest` + формула-id `harvest-fixture-v1` |
| `samples.jsonl` | одна строка на образец: `adapter`, `encryption_mode`, `pattern`, `pass`, `sample_id`, `latency_s`, `sha256`, `size`, `identity_ok` |
| `runs.jsonl` | строки §4 |
| `summary.json` | объект §4 |

Команды git — `git -C <корень worktree>`. При ненулевом коде git: `commit: null`, `dirty: true`, `comparable: false`, выход harness 1 после записи того, что успело записаться.

В [`.gitignore`](nra/.gitignore) добавить одну строку `bench/harvest/artifacts/*` и исключение `!bench/harvest/artifacts/.gitkeep`. Сами JSON/JSONL не коммитить. Путь `~/Desktop`, как в старом плане отчёта, не использовать.

---

## 6. Локальный срез и то, что он не делает

**Choice:** реализуется только срез A.

| Срез | Статус | Содержание |
| --- | --- | --- |
| A `local-fixture-v1` | этот ADR, делать сейчас | фикстура §2, NRA plain + aes-256-gcm, опциональные адаптеры со skip, схема §4, артефакты §5, без сети |
| B | не делать | полный матричный прогон на именованном датасете, HTTP Range, байты egress, USD из прайса, который принёс пользователь. megfile только тогда и только за `ImportError` → skip. Цену в код не зашивать. Скачивание CIFAR/Imagenette не добавлять |
| C | не Phase 2 | пилот PyTorch/vLLM, GPU idle, учебные steps/s. vLLM не зависимость harness |

Срез A не перемеривает [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md:544) и не подтверждает те цифры.

Точка входа из каталога `nra/`:

```bash
python3 -m bench.harvest --out bench/harvest/artifacts
```

Других флагов нет. Лишний аргумент — выход 2, каталог метрик не писать. Выход 0 — только валидный `summary.json` и зелёный NRA. Выход 1 — fail §3, битый JSON или git не прочитан.

---

## 7. Файлы для code / techwriter

Только пути. Поведение — в §2–§6, не в комментариях «по аналогии со старым бенчмарком».

Code, новые:

- `nra/bench/harvest/__init__.py`
- `nra/bench/harvest/__main__.py`
- `nra/bench/harvest/corpus.py`
- `nra/bench/harvest/schema.py`
- `nra/bench/harvest/artifacts.py`
- `nra/bench/harvest/runner.py`
- `nra/bench/harvest/adapters/__init__.py`
- `nra/bench/harvest/adapters/nra_adapter.py`
- `nra/bench/harvest/adapters/webdataset_adapter.py`
- `nra/bench/harvest/adapters/wids_adapter.py`
- `nra/bench/harvest/adapters/mds_adapter.py`
- `nra/bench/harvest/adapters/litdata_adapter.py`
- `nra/bench/harvest/adapters/ffcv_adapter.py`
- `nra/bench/harvest/adapters/lance_adapter.py`
- `nra/bench/harvest/tests/test_schema.py`
- `nra/bench/harvest/tests/test_skip_fail.py`
- `nra/bench/harvest/tests/test_nra_identity.py`
- `nra/bench/harvest/artifacts/.gitkeep`

Code, одна строка ignore (и парное исключение `.gitkeep`):

- `nra/.gitignore`

Techwriter: ни одного файла. [`README.md`](nra/README.md), [`CHANGELOG.md`](nra/CHANGELOG.md), whitepaper и отчёты не трогать, пока нет `comparable: true`. Даже тогда FPS не добавлять.

Не трогать: [`nra-core`](nra/nra-core), [`nra-python`](nra/nra-python), [`bench_tool`](nra/bench_tool), [`scripts/benchmarks`](nra/scripts/benchmarks), [`.github/workflows/ci.yml`](nra/.github/workflows/ci.yml).

Тесты среза A, без сети и без чужих пакетов:

- схема отвергает запрещённые ключи, числовой `egress_usd`, `win_claimed: true`, чужой `step_definition`;
- фейковый адаптер: отсутствие модуля → `skipped`; исключение после «установлен» → `failed` и код 1; NRA-ошибка не становится skip;
- при установленном колесе `import nra`: фикстура, plain и aes-256-gcm, identity, отказ aes без ключа, format guard version 3 / 32 байта. Нет колеса — этот тест падает, а не пропускается.

---

## 8. DoD и команды quality gate

Прогон из каталога `nra/`. `--all-features` нигде нет. `nra-python` в clippy и cargo test не включать.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings
cargo test --workspace --exclude nra-python --all-targets
python3 -m pip install maturin pytest
maturin build --release -m nra-python/Cargo.toml -i python3
python3 -m pip install nra-python/dist/*.whl
python3 -c "import nra"
python3 -m compileall nra-python bench/harvest
python3 -m pytest -q nra-python/tests
python3 -m pytest -q bench/harvest/tests
python3 -m bench.harvest --out bench/harvest/artifacts
git diff --check
```

`pytest -q nra-python/tests` по-прежнему против собранного колеса, как [`ci.yml`](nra/.github/workflows/ci.yml:74). Harness в этот workflow не добавлять.

DoD среза A:

- каталог артефактов содержит семь файлов §5;
- валидатор схемы молчит, `egress_usd` везде null, ключей FPS нет, `win_claimed` ложен;
- NRA `plain` и `aes-256-gcm` на `sequential` и `pinned_access`, pass `cold` и `warm`, все `ok`;
- отсутствующий конкурент даёт `skipped`, а не падение;
- [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2) и [`HEADER_SIZE`](nra/nra-core/src/format.rs:3) без diff;
- исторические документы без diff.

Зелёный срез A не равен exit gate [`Phase 2`](nra/docs/NRA_ROADMAP_2026-09-21.md:58). Победу не записывать.

---

## 9. Откат

Удалить каталог `nra/bench/harvest/` и строки ignore из §7. Артефакты локальные, их можно стереть вместе с каталогом. Формат архива не менялся — миграции байт нет. [`scripts/benchmarks`](nra/scripts/benchmarks) и [`bench_tool`](nra/bench_tool) этим ADR не затронуты, восстанавливать их не нужно.

Откат не включает force-push, перемещение тега `v2.6.0` и правку уже опубликованных отчётов.

---

## Запрещено при реализации этого ADR

Не делать: `git push`, тег `v2.7.0` или перенос `v2.6.0`, установку `NRA_PUBLISH`, PyPI, GitHub Release, HF sync, чтение токенов, revoke, purge истории, запись в Obsidian, смену header, `--all-features`, маркетинг FPS, заявление о победе без `comparable: true` (и даже с ним — не в срезе A).

## Brief — code

Не пушить. Не менять crates, workflow, README, CHANGELOG. Не импортировать [`scripts/benchmarks`](nra/scripts/benchmarks) и [`bench_tool`](nra/bench_tool).

1. Добавить пакет `bench/harvest` по списку §7.
2. `corpus.py` строит 32 файла по формуле §2 и `corpus_digest`.
3. `nra_adapter.py` пакует дефолтным [`BetaWriter`](nra/nra-python/src/lib.rs:1038) и читает [`BetaArchive.read_file`](nra/nra-python/src/lib.rs:166). Aes — фикстурный ключ `0x42`×32. Без ключа aes обязан упасть.
4. Остальные адаптеры: попытка импорта из §3; нет модуля — skip; есть — те же байты или fail. Свой AES не изобретать.
5. `schema.py` валидирует §4, включая запрет FPS-ключей и числового egress.
6. `runner.py` пишет §5, гоняет cold затем warm, ставит `comparable` только по правилу §4.
7. Тесты §7. Команды §8. В отчёте о реализации: список файлов, пункт ADR на каждый, команды и коды выхода, подтверждение, что запрещённые шаги не выполнялись.
