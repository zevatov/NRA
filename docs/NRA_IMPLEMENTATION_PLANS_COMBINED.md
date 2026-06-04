# 📋 NRA: Сводный План Реализации (Версии v1.0, v1.5, v6.8)

Этот документ объединяет все исторические планы реализации формата **NRA (Neural Ready Archive)**. Каждый пункт снабжен отметкой о его текущем статусе реализации.

---

## 🛠️ Легенда статусов
*   `[x] РЕАЛИЗОВАНО` — функционал полностью написан, протестирован локально и интегрирован в текущую кодовую базу.
*   `[ ] В ПЛАНАХ` — запланированная функциональность, прототип или фича в процессе активного R&D/тестирования на будущем серверном оборудовании (например, RTX 5090 / A100).

---

## 📑 Содержание
1.  [Бинарная спецификация и форматы манифеста](#1-бинарная-спецификация-и-форматы-манифеста)
2.  [Аппаратные оптимизации и I/O Engine](#2-аппаратные-оптимизации-и-io-engine)
3.  [Шифрование, дедупликация и кодеки](#3-шифрование-дедупликация-и-кодеки)
4.  [Многопоточность, IPC и DataLoader интеграция](#4-многопоточность-ipc-и-dataloader-интеграция)
5.  [Векторные пространства, индексирование и семантика](#5-векторные-пространства-индексирование-и-семантика)
6.  [Сетевое облачное стриминг-вещание (HTTP Range)](#6-сетевое-облачное-стриминг-вещание-http-range)
7.  [NRA Registry (Глобальный реестр эмбеддингов)](#7-nra-registry-глобальный-реестр-эмбеддингов)
8.  [CLI, GUI и утилиты автоматизации](#8-cli-gui-и-утилиты-автоматизации)
9.  [Планируемые доработки версии v6.8 "Dynamic Edge"](#9-планируемые-доработки-версии-v68-dynamic-edge)

---

## 1. Бинарная спецификация и форматы манифеста

### `[x] Magic и Базовый 32-байтный заголовок`
*   **Реализовано в:** [nra-core/src/format.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/format.rs), [nra-core/src/reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/reader.rs)
*   **Описание:** 32-байтный бинарный заголовок с magic bytes `NRA\0`, флагами компрессии/эмбеддингов, смещениями и размерами манифеста и секции данных.

### `[x] Flat Manifest & O(1) Lookups (repr(C, align(64)))`
*   **Реализовано в:** [nra-core/src/manifest.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/manifest.rs)
*   **Описание:** Выравнивание структуры `FlatFileRecord` строго по границам 64-байтных кэш-линий процессора (`align(64)`) для предотвращения False Sharing в no-GIL многопоточности.

### `[x] Header Bloom Filter`
*   **Реализовано в:** [nra-core/src/manifest.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/manifest.rs)
*   **Описание:** Интеграция 8KB битовой карты Блум-фильтра на основе Blake3-хешей имен файлов в начало манифеста для исключения бинарного поиска при промахах (проверка за 15 наносекунд).

### `[x] Landmarked Varint Indexing`
*   **Реализовано в:** [nra-core/src/varint_manifest.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/varint_manifest.rs)
*   **Описание:** Сжатие метаданных через LEB128 Varints с размещением Landmark-точек выравнивания каждые $K=128$ записей для сокращения размера манифеста на 45% при сохранении случайного доступа.

### `[x] Zstd Manifest Compression`
*   **Реализовано в:** [nra-core/src/manifest.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/manifest.rs)
*   **Описание:** Сжатие больших MsgPack/FlatBuffers манифестов алгоритмом Zstd с автоматическим детектированием заголовка `0x28B52FFD` при чтении.

---

## 2. Аппаратные оптимизации и I/O Engine

### `[x] Векторизованный ввод-вывод (Scatter-Gather / Parallel pread)`
*   **Реализовано в:** [nra-core/src/vectored_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/vectored_reader.rs)
*   **Описание:** Параллельный опрос файловых дескрипторов через неблокирующий системный вызов `pread` на уровне Rayon-потоков в обход взаимных блокировок.

### `[x] madvise Speculative Hinting`
*   **Реализовано в:** [nra-core/src/beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs), [nra-python/nra_datasets/pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)
*   **Описание:** Спекулятивные подсказки ядру ОС (`MADV_WILLNEED` / `MADV_DONTNEED`) при префетче и деструкции буферов для снижения промахов TLB и предотвращения раздувания страничного кэша.

### `[x] Page Cache Eviction Sweep`
*   **Реализовано в:** [nra-core/src/beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs)
*   **Описание:** Принудительное очищение кэша страниц RAM Linux для корректного замера "холодных" показателей ввода-вывода (TTFB).

### `[x] Dynamic Page-Aligned Block Padding (4KB)`
*   **Реализовано в:** [nra-core/src/beta_writer.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_writer.rs)
*   **Описание:** Выравнивание твердотельных solid-блоков по физическим страницам памяти 4KB для оптимизации DMA передачи.

### `[x] Rayon Core Pinning & CPU Affinity`
*   **Реализовано в:** [nra-core/src/lib.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/lib.rs)
*   **Описание:** Привязка рабочих системных нитей к физическим ядрам CPU для предотвращения инвалидации L1/L2 кэша.

### `[ ] Слой GPUDirect Storage (GDS) и nvcomp`
*   **Статус:** **В ПЛАНАХ (R&D на RTX 5090 / A100)**
*   **Описание:** Интеграция `kvik-rs` для прямого копирования с NVMe SSD в VRAM GPU по шине PCIe, минуя DRAM и CPU хоста, а также декомпрессия Zstd на CUDA ядрах.

---

## 3. Шифрование, дедупликация и кодеки

### `[x] FastCDC Дедупликация + Solid Blocks`
*   **Реализовано в:** [nra-core/src/dedup.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/dedup.rs), [nra-core/src/beta_writer.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_writer.rs)
*   **Описание:** Нарезка файлов на чанки с использованием Gear-хэша и FastCDC-алгоритма, исключающая дублирование идентичных блоков в архиве.

### `[x] AES-256-GCM Zero-Allocation`
*   **Реализовано в:** [nra-core/src/crypto.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/crypto.rs)
*   **Описание:** In-place шифрование и расшифрование блоков с использованием thread-local статических буферов в обход аллокаций в куче.

### `[x] Гибридный энтропийный тьеринг (Adaptive Pass-Through)`
*   **Реализовано в:** [nra-core/src/beta_writer.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_writer.rs)
*   **Описание:** Автоопределение высокой энтропии (JPEG, FLAC) и запись таких блоков как `Codec::None` (raw) для экономии CPU на декомпрессию.

### `[x] Zstd Dictionary Training`
*   **Реализовано в:** [nra-core/src/beta_writer.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_writer.rs)
*   **Описание:** Обучение Zstd-словарей на малых текстовых файлах для сжатия до 40% с автоотключением на архивах менее 1MB.

---

## 4. Многопоточность, IPC и DataLoader интеграция

### `[x] Zero-Copy Shared Memory IPC`
*   **Реализовано в:** [nra-python/src/lib.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/src/lib.rs), [nra-python/nra_datasets/pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)
*   **Описание:** Возврат воркерами PyTorch DataLoader дескрипторов `torch.frombuffer()` в POSIX Shared Memory вместо ресурсоемкой pickle-сериализации.

### `[x] Async SHM Ring Buffer & Quantum Superposition Buffer`
*   **Реализовано в:** [nra-core/src/shm_cache.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/shm_cache.rs), [nra-core/src/beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs)
*   **Описание:** Кольцевой 8-слотовый shared memory буфер емкостью 4MB на слот для фонового префетча и распаковки solid-блоков.

### `[x] Cooperative Decompression Table (Mycelium Network Workers)`
*   **Реализовано в:** [nra-core/src/shm_cache.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/shm_cache.rs)
*   **Описание:** Координация воркеров через Compare-and-Swap (CAS) флаги в общей таблице для исключения дублирования распаковки одного и того же блока.

### `[x] no-GIL Multithreading в PyO3`
*   **Реализовано в:** [nra-python/src/lib.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/src/lib.rs)
*   **Описание:** Вызов макросов `py.allow_threads` на время дискового I/O в Rust, освобождающий Python GIL для параллельного DataLoader.

### `[x] PyTorch / JAX / TF Datasets`
*   **Реализовано в:** [nra-python/nra_datasets/__init__.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/__init__.py)
*   **Описание:** Нативные датасеты `NRAMapDataset`, `NRACloudDataset` и `NRAIterableDataset` с поддержкой экспорта через DLPack в JAX и TensorFlow.

### `[x] Dynamic Lookahead (RAM-ограничение буфера)`
*   **Реализовано в:** [nra-core/src/beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs)
*   **Описание:** Авторегулировка глубины префетчинга в зависимости от свободной системной памяти хоста для предотвращения падения процессов по OOM.

---

## 5. Векторные пространства, индексирование и семантика

### `[x] Гравитационное семантическое линзирование (Hilbert Lensing Layout)`
*   **Реализовано в:** [nra-core/src/lensing.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/lensing.rs), [nra-python/nra_datasets/lensing.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/lensing.py)
*   **Описание:** Сортировка файлов на диске вдоль фрактальной кривой Гильберта на 2D PCA проекции эмбеддингов для сохранения локальности при перемешивании.

### `[x] Голографическое прогрессивное чтение (Holographic Tensor Representation)`
*   **Реализовано в:** [nra-core/src/beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs), [nra-python/src/lib.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/src/lib.rs)
*   **Описание:** Считывание низкочастотной основы файлов (например, сжатого эмбеддинга или уменьшенного разрешения изображения) с отгрузкой высокочастотных деталей по запросу (ускорение до 2x).

### `[x] Эпигенетический реиндексатор (Hardware-Aware Curriculum Sorter)`
*   **Реализовано в:** [nra-python/nra_datasets/curriculum.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/curriculum.py)
*   **Описание:** Группировка файлов по значению лоссов внутри физических solid-блоков на диске. Сокращает seek-переходы накопителя на 75% при сохранении эффекта Curriculum Learning.

### `[x] Poincaré Семантическое Самовосстановление`
*   **Реализовано в:** [nra-core/src/self_healing.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/self_healing.rs)
*   **Описание:** Замена утерянных/поврежденных секторов близкими семантическими аналогами (по расстоянию Пуанкаре), обеспечивающая беспрерывность многодневного DDP обучения без остановок.

### `[ ] Riemannian Manifold Prefetching & Poincaré EmaPredictor`
*   **Статус:** **В ПЛАНАХ (R&D стадия)**
*   **Описание:** Использование геодезического движения градиентов на диске Пуанкаре для упреждающего наполнения кэша с точностью до 99% при обучении RAG-моделей.

---

## 6. Сетевое облачное стриминг-вещание (HTTP Range)

### `[x] Async HTTP Range-Query Cloud Reader`
*   **Реализовано в:** [nra-core/src/async_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/async_reader.rs)
*   **Описание:** Запросы partial range (`Range: bytes=...`) по HTTP для загрузки только нужных solid-блоков из облака без скачивания всего архива.

### `[x] Сетевой адаптивный Exponential Backoff`
*   **Реализовано в:** [nra-core/src/async_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/async_reader.rs)
*   **Описание:** Автоматический пересчет таймаутов и повтор сетевых запросов при ошибках 429 (Rate Limiting) со стороны CDN (например, Hugging Face LFS / S3).

### `[x] Block-Group Shuffling в DeterministicSampler`
*   **Реализовано в:** [nra-core/src/sampler.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/sampler.rs)
*   **Описание:** Ограничение перемешивания рамками скользящего окна из $K$ блоков для сохранения cache hit rate на уровне ~90% при облачном стриминге.

---

## 7. NRA Registry (Глобальный реестр эмбеддингов)

### `[ ] Глобальный Registry API & SQLite Кеш`
*   **Статус:** **В ПЛАНАХ (Проектирование и SDK)**
*   **Описание:** Content-addressable база эмбеддингов с API `/api/v1/lookup` и криптографической подписью Ed25519 для защиты от Data Poisoning. Включает локальный офлайн-кеш SQLite.

---

## 8. CLI, GUI и утилиты автоматизации

### `[x] CLI: nra pack/unpack/info/verify`
*   **Реализовано в:** [nra-cli/src/main.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-cli/src/main.rs)
*   **Описание:** CLI-инструмент на базе Clap для упаковки директорий, верификации целостности CRC32/SHA-256 и быстрого просмотра метаданных манифеста.

### `[x] Zero-Dependency MCP Server`
*   **Реализовано в:** [nra-python/nra_datasets/mcp_server.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/mcp_server.py)
*   **Описание:** JSON-RPC 2.0 stdio-сервер для протокола Model Context Protocol (MCP), позволяющий ИИ-агентам выполнять семантический поиск (`nra_search`), чтение структуры (`nra_manifest`) и извлечение данных (`nra_extract`).

### `[x] Criterion Benchmarks`
*   **Реализовано в:** [nra-core/benches/read_benchmark.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/benches/read_benchmark.rs)
*   **Описание:** Комплексные Criterion бенчмарки для тестирования последовательного сканирования, случайного точечного доступа и оверхеда шифрования.

---

## 9. Планируемые доработки версии v6.8 "Dynamic Edge"

### `[ ] Универсальный каскад автоадаптации под железо (Hardware-Aware Universal Fallback Cascade)`
*   **Статус:** **Внедряется в v6.8**
*   **Описание:** Автоопределение железа при запуске: GDS на Linux (если кучи/драйверы доступны) $\rightarrow$ UMA Buffer на macOS $\rightarrow$ Shared Memory IPC $\rightarrow$ Pure Python Fallback.

### `[ ] MVCC Dynamic Append API (delta_pack)`
*   **Статус:** **Внедряется в v6.8**
*   **Описание:** Дозапись новых solid-блоков в конец архива с перезаписью заголовка смещений. Поддержка сохранения старых заголовков (MVCC) для защиты от сбоев питания во время записи.

### `[ ] Умный инсталлятор PyTorch в deploy_and_test.py`
*   **Статус:** **Внедряется в v6.8**
*   **Описание:** Скрипт автоматического обнаружения CUDA драйверов в системе (например, Blackwell RTX 5090) и подбора совместимых wheel-пакетов PyTorch.

### `[ ] Безопасность типов в декодерах (.tobytes())`
*   **Статус:** **Внедряется в v6.8**
*   **Описание:** Принудительное преобразование zero-copy `memoryview`/`NraBuffer` объектов в тип `bytes` перед передачей в пользовательские PIL / soundfile декодеры для избежания `AttributeError`.

### `[ ] Релятивистский DDP-балансировщик (pytorch_ddp.py)`
*   **Статус:** **Внедряется в v6.8**
*   **Описание:** Корректировка `holographic_ratio` для отстающих воркеров (stragglers) в распределенной среде PyTorch DDP на основе EMA-времени шага.

### `[ ] WebAssembly (WASI) Edge-Reader`
*   **Статус:** **Внедряется в v6.8**
*   **Описание:** Сборка Rust-ядра под WASM/WASI для интеграции в Cloudflare Workers и запуска клиентских RAG-агентов.
