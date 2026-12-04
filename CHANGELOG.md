# CHANGELOG / ЖУРНАЛ ИЗМЕНЕНИЙ

## [2.7.0] - 2026-12-04 — Final Research Snapshot (EOL / Archived)

> **End of Active Format Support:** Active product development and maintenance of the `.nra` archive format ended on **2026-12-04**. Version `2.7.0` is preserved on GitHub `main` as a **source-only final research snapshot** (no `v2.7.0` git tag, no PyPI or crates.io release; PyPI remains at legacy `1.0.2`). See [`README.md`](README.md) and [`docs/NRA_ROADMAP_2026-12-04.md`](docs/NRA_ROADMAP_2026-12-04.md) for the full systems postmortem, late-2026 production alternatives, and deferred ITMO academic research scope.

### Security & Correctness Hardening (Phase 0/1 & 177-Finding Audit)
- **Authenticated Encryption (`crypto_version=1`, flag `0x200`):** AES-256-GCM writes use 12-byte CSPRNG nonces and bind AAD `NRA1||uuid||offset_le_u64` while keeping the 32-byte binary header (`FORMAT_VERSION = 3`). Legacy empty-AAD decrypt remains restricted to `crypto_version=0` (no dual-try). `StreamBetaWriter::finalize` records `summary.encrypted`, and `delta_pack` explicitly rejects encrypted archives (`InvalidInput`) before writing.
- **Fail-Closed Reads, Packing & Zip-Slip Confinement (`P0-01`, `P0-07`, `P0-09`, `QA-B2`):** Ordinary `BetaReader::read_file` and sibling read paths return `Err` on corruption (lossy/zero fallback is strictly opt-in). Extraction enforces `safe_relative_path` confinement against path traversal (`..`, absolute paths, drive prefixes) and exits non-zero on failure. Packing fails closed on unreadable files, symlink loops, and `u32` size overflows.
- **Canonical Integrity Verification (`QA-B1`, `QA-B4`):** `nra-cli verify-beta` verifies canonical embedded manifests and per-chunk BLAKE3 digests end-to-end.
- **Bounded Parser Allocations (`limits.rs`, `P0-05`, `P0-06`):** Enforced strict parser and decompression caps (`MAX_MANIFEST_BYTES` 64 MiB, compressed block 32 MiB, uncompressed block 64 MiB, file 4 GiB, path 4096 bytes) so malformed inputs return clean errors instead of panicking or exhausting memory.
- **SHM, Registry & DDP Fixes (`P1-16`, `QA-B3`):** POSIX SHM cache is opt-in (`NRA_SHM_CACHE=1`/`true`), created `0o600`, and gated to Unix (`#[cfg(target_family = "unix")]`), refusing foreign or group/world-writable segments. `nra-registry-server` tar upload validates regular files, sanitizes paths, enforces entry/byte caps, and cleans up partial outputs on HTTP 400. Fixed PyTorch DDP sampler `ZeroDivisionError` edge cases and FFI boundary panics.
- **Python Packaging & Credential Hygiene:** Wheel required dependencies remain empty with optional extras (`torch`, `hf`, `numpy`, `jax`, `tf`, `all`), avoiding eager `torch` imports on `import nra_datasets`. Scratch Hugging Face scripts read `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` exclusively from environment variables.

### Reproducible Benchmark Harness & CI Hygiene
- **Benchmark Harness (`bench/harvest` Slice A):** Added schema-validated (`schema_version = 1`) reproducible local fixture generator and measurement harness (`local-fixture-v1`) with unit tests (`bench/harvest/tests`) preserved for future academic ablation studies.
- **Gated CI/Release Workflows:** Added standalone `.github/workflows/ci.yml` (whitespace check, `rustfmt`, `clippy -D warnings`, workspace tests, Linux `maturin` wheel build + `pytest`) and gated tag-based release/publish workflows behind `vars.NRA_PUBLISH == 'true'`.
- **Repository Cleanup & Postmortem Documentation (2026-12-04):** Removed ~225 MB of tracked font/asset duplicates (`.fonts*`, `docs/assets_old/`, draft README copies, `test_theme*`), rewrote `README.md`, `README_RU.md`, and `SECURITY.md` as an honest R&D Case Study & Systems Postmortem, and recorded canonical closeout decisions in `docs/NRA_ROADMAP_2026-12-04.md` and `docs/NRA_HANDOFF_NEXT_2026-12-04.md`.

## [v2.6.0] - 2026-06-18

### Исправления ошибок (Bug Fixes)
- **Устранение утечек префетча (Prefetch Task Leak Fix):**
  - Исправлена утечка фоновых задач Tokio в `CloudArchive::set_prefetch_schedule`, которые не завершались и удерживали циклические ссылки на архивы. Внедрен `prefetch_handle: Mutex<Option<JoinHandle<()>>>` и деструктор `Drop` для принудительного прерывания фоновых задач.
- **Поддержка read_block_decompressed в облачном архиве (Cloud Block Decompression Support):**
  - Добавлен метод `read_block_decompressed` в `AsyncBetaReader` (в Rust core) и экспортирован в `CloudArchive` (в Python bindings). Это устранило AttributeError исключения и зависания воркеров PyTorch DataLoader в облачном режиме при включенной опции `auto_metamorphic=True`.
- **Deduplication запросов предвыборки (In-Flight Prefetch Dedup):**
  - Добавлен учет `in_flight: Mutex<HashSet<u64>>` при асинхронном префетче, предотвращающий дублирование дисковых и сетевых запросов.
- **Отключение последовательного отката (No Shuffle Sequential Fallback):**
  - Запрещен последовательный prefetch fallback при включенном shuffle, что исключает избыточный трафик.
- **Исправление знака дельты в бенчмарке:**
  - Исправлена ошибка отображения знака и текста дельты производительности в отчетах.

### Новые возможности (Features)
- **Гетерогенный mixed датасет (Mixed Real-world Dataset):**
  - Создан тестовый гетерогенный датасет `mixed` (500 реальных сэмплов JPEG + текст WAV без синтетики), упакованный с адаптивным размером блока и интегрированный в бенчмарк.
- **Интеграция с Hugging Face Streaming:**
  - Добавлены трансформации ресайза изображений и паддинга аудио в бенчмарке для стабильной работы HF Streaming.

### Документация (Documentation)
- **ai_rules.md:** Добавлены **Правила 69** (In-Flight Prefetch Dedup), **70** (No Sequential Prefetch Fallback under Shuffle) и **71** (Source-Cell Verification Rule).
- **README.md**: Первичный проход демаркетинга (удалены недостоверные утверждения о 1265x/1500x/Zero-Download).
- **Cargo.toml** и `nra_datasets/__init__.py`: Версия повышена до `2.6.0`.

## [v2.5.0] - 2026-06-17

### Новые возможности (Features)
- **Thread-Based Workers (ThreadPoolExecutor Loader) (#23):**
  - Реализован экспериментальный многопоточный загрузчик `NRAThreadedDataLoader` на основе `concurrent.futures.ThreadPoolExecutor` в качестве легкой альтернативы стандартному PyTorch `DataLoader`.
  - Загрузчик оптимизирован для Python 3.13+ Free-Threaded (no-GIL) и позволяет выполнять I/O операции и распаковку блоков параллельно без оверхеда на IPC и сериализацию.
  - Добавлена функция `is_gil_disabled()` для автоопределения статуса GIL в рантайме.
  - Реализован метод `to_threaded_loader` в классах `NRAMapDataset` и `NRAIterableDataset` для автоматического или принудительного перехода на `NRAThreadedDataLoader`.
  - Добавлен автоматический fallback-режим: если GIL включен и не передан флаг `force=True`, загрузчик автоматически откатывается на стандартный PyTorch `DataLoader`.

### Документация (Documentation)
- **ai_rules.md:** Добавлено **Правило 68** (Thread Workers: experimental, no-GIL detection and fallback).
- **nra_optimization_ideas.md:** Обновлен статус Идеи #23 (`[x] ВЫПОЛНЕНО (v2.5, EXPERIMENTAL)`).
- **ПЛАН_v2x.md:** Фаза 5 переведена в статус `[ВЫПОЛНЕНО]`.
- **Cargo.toml**: Версия повышена до `2.5.0`.

### Тестирование (Testing)
- Создан новый тестовый модуль `nra-python/tests/test_threaded_loader.py` с 10 юнит- и интеграционными тестами, покрывающими работу Map/Iterable датасетов в многопоточном режиме, fallback-логику, drop_last, custom collate и sampler.

## [v2.3.0] - 2026-06-17

### Новые возможности (Features)
- **Metamorphic Codec (Hybrid Lazy Repacking) (#25):**
  - Реализована фоновая ленивая запись декомпрессированных solid-блоков в сыром (raw) формате без оверхеда на сжатие/CPU во время первой эпохи обучения.
  - Добавлен менеджер `MetamorphicManager` в Python с фоновым `ThreadPoolExecutor` и защитой от переполнения очереди (лимит 16 concurrent tasks) во избежание OOM.
  - Реализован автоматический перехват (interception) горячих блоков во время последующих эпох (`epoch >= 2`) с загрузкой напрямую в Rust-кэш через `BetaArchive.insert_prefetched_block`, обходя дисковый I/O и ZSTD-распаковку оригинального архива.
  - Реализован прозрачный fallback-режим на чтение оригинальных блоков при частичном кэшировании или отсутствии/повреждении файлов горячего кэша.
- **Интеграция с PyTorch Dataset & DataLoader:**
  - Поддержка `auto_metamorphic` и `hot_cache_dir` встроена в `NRAMapDataset` и `NRAIterableDataset`.
  - Реализовано обнуление `_metamorphic_manager` в методах `__getstate__` и `__setstate__` для беспрепятственной pickling-сериализации воркеров DataLoader при `num_workers > 0`.
  - Добавлено корректное завершение (`shutdown`) пула потоков менеджера в методах `__del__` датасетов для исключения утечки системных ресурсов.

### Документация (Documentation)
- **ai_rules.md:** Добавлено **Правило 67** (Metamorphic hybrid lazy strategy).
- **nra_optimization_ideas.md:** Обновлен статус Идеи #25 (`[x] ВЫПОЛНЕНО (v2.3)`).
- **ПЛАН_v2x.md:** Фаза 4 переведена в статус `[ВЫПОЛНЕНО]`.
- **Cargo.toml** и `nra_datasets/__init__.py`: Версия повышена до `2.3.0`.

### Тестирование (Testing)
- Создан тестовый модуль `nra-python/tests/test_metamorphic.py` с 4 интеграционными и юнит-тестами (проверка работы менеджера, MapDataset, IterableDataset и корректность fallback-режима).

## [v2.2.0] - 2026-06-17

### Новые возможности (Features)
- **io_uring SQPOLL & Registered Buffers (#21):**
  - Реализован высокопроизводительный Linux-асинхронный движок чтения блоков на базе `io-uring`.
  - Добавлен координатор `UringCoordinator` с фоновым потоком поллинга CQ-событий для исключения накладных расходов от Tokio рантайма в синхронных PyTorch воркерах.
  - Интегрирован пул зарегистрированных буферов (registered buffers размером 4MB) и зарегистрированных файлов (registered files) для минимизации копирования памяти и переключения контекста ядра.
  - Обеспечен кроссплатформенный fallback-режим для macOS, Windows и WASM на базе синхронного и пула блокирующих потоков.
  - Параметр `use_io_uring` выведен в конструктор `BetaArchive` на уровне PyO3 биндингов, а также в классы `NRAMapDataset` и `NRAIterableDataset`.

### Документация (Documentation)
- **ai_rules.md:** Добавлено **Правило 66** о безопасном завершении и деструкции io_uring SQPOLL потоков без утечек.
- **nra_optimization_ideas.md:** Обновлен статус Идеи #21 (`[x] ВЫПОЛНЕНО (v2.2)`).
- **ПЛАН_v2x.md:** Фаза 3 переведена в статус `[ВЫПОЛНЕНО]`.

### Тестирование (Testing)
- Написаны юнит-тесты на стороне Rust (`test_io_uring_reader_sqpoll_read` и `test_io_uring_reader_async_read`).
- Написан новый набор Python тестов в `tests/test_io_uring.py` для сквозного тестирования параметра `use_io_uring` в датасетах и биндингах.

## [v2.1.0] - 2026-06-17

### Новые возможности (Features)
- **Gravitational Lensing Layout (#16):**
  - Интегрирована гравитационная сортировка (2D PCA + Hilbert curve) для физического упорядочивания файлов по сходству эмбеддингов.
  - Добавлена функция `compute_lensing_order` для вычисления порядка и утилита `repack_with_lensing` для перепаковки архивов с сохранением $O(\log N)$ структуры имен файлов в манифесте.
  - Подключены методы `apply_lensing_order` и `enable_lensing` в `NRAMapDataset`, `NRACloudDataset` и `NRAIterableDataset` для автоматического применения lensing-сортировки из словарей и внешних JSON-файлов.
- **Speculative Markov Chain Prefetch (#24):**
  - Подтверждена интеграция спекулятивного префетча на базе `MarkovChainPredictor` для упреждающего кэширования блоков при нелинейных обращениях.
  - Рефакторинг: убран избыточный поток префетча из Python PyO3 bindings (`BetaArchive`), перенаправив запросы напрямую в асинхронную подсистему `BetaReader`. Устранены дедлоки GIL и зависания воркеров (ошибка self-join в деструкторе `BetaReader`).

### Документация (Documentation)
- **ai_rules.md:** Добавлено **Правило 65** о правильной валидации физического порядка расположения блоков (монотонность `get_file_block_offset`) при тестировании Gravitational Lensing.
- **nra_optimization_ideas.md:** Обновлен статус Идеи #16 (`[x] ВЫПОЛНЕНО (v2.1)`) и Идеи #24 (`[x] ВЫПОЛНЕНО (v2.0)`).
- **ПЛАН_v2x.md:** Фаза 2 переведена в статус `[ВЫПОЛНЕНО]`.

### Тестирование (Testing)
- Написаны новые тесты на Python (всего 66 тестов теперь проходят без ошибок):
  - `test_lensing.py` — проверка PCA, кривой Гильберта, перепаковки и монотонности смещений.
  - `test_markov_prefetch.py` — проверка обучения Марковского предиктора, предсказания переходов и интеграции с датасетами без зависаний.

## [v2.0.1] - 2026-06-17

### Исправления (Bug Fixes)
- **Rust (nra-core):**
  - **BUG 25:** Предотвращено переполнение кэша блоков (`cache thrashing`) из-за дублирующихся записей в `block_cache_order` путём дедупликации перед push.
  - **BUG 26:** Устранено удержание блокировки mutex в `prefetch` во время поиска по манифесту (manifest lookups) в `next_prefetch_offset`, что сократило время блокировок.
  - **BUG 24:** Линейный поиск `file_id` в `read_chunk` оптимизирован до $O(1)$ при помощи хэш-карты обратного соответствия.
  - **BUG 27:** Устранены риски переполнения целых чисел (integer overflow) на 32-битных платформах в функции `adjust_lookahead_based_on_ram` путём приведения литералов к `u64`.
  - **BUG 28:** Добавлен предохранитель (`guard`) для вызовов `madvise(MADV_DONTNEED)`: вызовы происходят только при `num_workers <= 1` или активном `SHM cache`, предотвращая взаимное высечение страниц параллельными воркерами.
  - **BUG 21:** Исправлено время жизни CPU fallback (SafePtr/SafeMutPtr) в `gpu_decompress.rs` путём оборачивания Rayon-секций в `rayon::scope`.
  - **BUG 23:** Рефакторинг prefetch-потока в `beta_reader.rs`: сырой небезопасный указатель `self_ptr` заменён на слабую ссылку `std::sync::Weak<BetaReader>`, что исключило риски зависания/dangling указателя.

- **Rust PyO3 Bindings (nra-python):**
  - **BUG 2:** Повышена безопасность времени жизни `NraBuffer`: теперь в `__getbuffer__` увеличивается strong count связанного `Arc`, а в `__releasebuffer__` уменьшается, что исключает преждевременное освобождение памяти Python-буфера.
  - **BUG 5:** Добавлена строгая валидация входящих из Python указателей на память и размеров буферов в `decompress_batch_gpu` перед выполнением unsafe-приведений.
  - **BUG 4:** Избежаны дедлоки GIL в фоновом потоке eBPF: `start_polling` больше не вызывает GIL-метод обратного вызова из фонового треда, события передаются по механизму расписания prefetch.
  - **BUG 6:** Исправлена утечка потоков в `BetaArchive.set_prefetch_schedule`: запуск нового prefetch-потока теперь корректно дожидается (`join()`) завершения предыдущего.

- **Python (nra_datasets):**
  - **BUG 12:** Добавлено освобождение файловых дескрипторов и остановка dummy eBPF префетчера в секции `finally` метода `__iter__` во избежание утечек дескрипторов.
  - **BUG 14:** Задано нижнее ограничение на Lorentz-коэффициент `_active_ratio` равным `0.3` во избежание чрезмерного снижения частоты холографического чтения при росте задержек.

### Документация (Documentation)
- Обновлены правила в [ai_rules.md](ai_rules.md):
  - **Правило 61:** Синхронизация CUDA-потоков после nvcomp.
  - **Правило 62:** Запрет записи через Python Buffer Protocol на GPU буферы.
  - **Правило 63:** Процесс-безопасная Pickle/Fork сериализация датасетов и сэмплеров.
  - **Правило 64:** Минимальное покрытие тестами.
- Добавлены ловушки (anti-patterns):
  - **Ловушка 13:** Утечка файловых дескрипторов при eBPF.
  - **Ловушка 14:** GC-гонки с `torch.data_ptr()`.
  - **Ловушка 15:** Tokio Runtime Drop Order в CloudArchive.

### Тестирование (Testing)
- Добавлен полный набор новых юнит-тестов (всего 61 тест на Python):
  - `test_serialization.py`: Сериализация/Pickle для Map и Iterable датасетов.
  - `test_ddp_sampler.py`: Корректность работы сэмплеров в Distributed Data Parallel (DDP) режиме.
  - `test_hf_adapter.py`: Валидация интеграции с Hugging Face datasets.
  - `test_pure_python.py`: Чтение и запись архивов чисто средствами Python.
  - Дополнительные проверки в `test_gpu_ebpf_integration.py` на отсутствие утечек FD и сброс GPU-кэша блоков между эпохами.
