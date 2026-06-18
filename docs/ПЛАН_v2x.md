# 🚀 План реализации NRA v2.x — Финальная версия

> **Исполнитель:** Gemini 2.5 Flash High (реализация)  
> **Ревьюер:** Claude Opus (code review после каждой фазы)  
> **Тестер:** Claude Opus (финальная проверка на баги/hallucinations)  
> **Площадки:** Только локально. PyPI/GitHub/HuggingFace — позже после полного тестирования.

---

## 📊 Карта версий

```mermaid
graph LR
    V2["v2.0.0<br/>(база)"] --> V201["v2.0.1<br/>ФАЗА 1"]
    V201 --> V210["v2.1.0<br/>ФАЗА 2"]
    V210 --> V220["v2.2.0<br/>ФАЗА 3"]
    V220 --> V230["v2.3.0<br/>ФАЗА 4"]
    V230 --> V250["v2.5.0<br/>ФАЗА 5"]
    V250 --> V260["v2.6.0<br/>ФАЗА 0<br/>ДОВЕРИЕ"]
    V260 --> V300["v3.0.0<br/>АРХИТЕКТУРА"]
    
    style V2 fill:#f59e0b
    style V201 fill:#22c55e
    style V210 fill:#22c55e
    style V220 fill:#22c55e
    style V230 fill:#22c55e
    style V250 fill:#22c55e
    style V260 fill:#ef4444
    style V300 fill:#6366f1
```

| Git tag | Cargo version | Ветка | Описание |
|---------|--------------|-------|----------|
| `v2.0.0` | 2.0.0 | `dev-2.0.0` | Текущая (eBPF + GPU) |
| `v2.0.1` | 2.0.1 | `dev-2.0.0` | Стабилизация: багфиксы + тесты [ВЫПОЛНЕНО] |
| `v2.1.0` | 2.1.0 | `dev-2.0.0` | Hilbert Sort + Markov интеграция [ВЫПОЛНЕНО] |
| `v2.2.0` | 2.2.0 | `dev-2.0.0` | io_uring SQPOLL [ВЫПОЛНЕНО] |
| `v2.3.0` | 2.3.0 | `dev-2.0.0` | Hot Cache (hybrid lazy) [ВЫПОЛНЕНО] |
| `v2.5.0` | 2.5.0 | `dev-2.0.0` | Thread Workers (experimental) [ВЫПОЛНЕНО] |
| `v2.6.0` | 2.6.0 | `dev-2.0.0` | **Доверие: prefetch dedup, benchmark overhaul, de-marketing** [В РАБОТЕ] |
| `v3.0.0` | 3.0.0 | `dev-3.0.0` | Двухуровневый layout + semantic dedup |

---

## Распределение задач: Gemini vs Claude

| Тип задачи | Исполнитель | Почему |
|------------|-------------|--------|
| **Unsafe Rust** (BUG 2, 5, 23, gpu_decompress) | Gemini Flash → **Opus review обязателен** | Pointer safety, lifetime, UB |
| **Python интеграция** (pytorch.py, тесты) | Gemini Flash → Opus review | Логика средней сложности |
| **Новые модули** (metamorphic.py, threaded_loader.py) | Gemini Flash → Opus review | Новый код, нужна проверка архитектуры |
| **Документация** (ai_rules.md, README, changelog) | Gemini Flash → лёгкий Opus review | Низкий риск |
| **io_uring SQPOLL** (Linux kernel API) | Gemini Flash → **Opus review обязателен** | Kernel API, привилегии, security |
| **Тесты** | Gemini Flash | Стандартная работа |

---

## 🟢 ФАЗА 1: v2.0.1 — «Стабилизация»

> **Цель:** Исправить 16 багов из аудита, покрыть тестами, обновить документацию.  
> **Исполнитель:** Gemini 2.5 Flash High  
> **Review:** Claude Opus — полный code review Rust unsafe + Python serialization  

### 1.1 Критические баги Rust (Opus review обязателен)

#### [MODIFY] [lib.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/src/lib.rs)

| BUG | Критичность | Описание | Исправление |
|-----|:-----------:|----------|-------------|
| **5** | 🔴 | `decompress_batch_gpu` — unvalidated pointers | Валидация ptr != 0, bounds-check sizes |
| **4** | 🔴 | `start_polling` — GIL в фоновом потоке | Канал `mpsc` вместо `with_gil()` |
| **2** | 🔴 | `NraBuffer.__getbuffer__` lifetime | `Arc::clone()` в getbuffer, decrement в releasebuffer |
| **6** | 🟡 | Утечка prefetch потоков | `Mutex<Option<JoinHandle>>`, join перед новым spawn |

#### [MODIFY] [beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs)

| BUG | Критичность | Описание | Исправление |
|-----|:-----------:|----------|-------------|
| **23** | 🔴 | Dangling `self_ptr` в prefetch thread | Рефакторинг: raw pointer → `Arc<Self>` |
| **25** | 🟡 | Дублированные записи в cache order | Дедупликация перед push |
| **26** | 🟡 | Mutex held during manifest lookup | Выделить lookup в отдельный scope |
| **24** | 🟢 | O(N×M) линейный поиск | HashMap для O(1) lookup |
| **27** | 🟢 | Integer overflow на 32-bit | Литералы к `u64` |
| **28** | 🟢 | `advise_dontneed` evicts другой воркер | cfg guard: только если workers ≤ 1 |

#### [MODIFY] [gpu_decompress.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/gpu_decompress.rs)

| BUG | Критичность | Описание | Исправление |
|-----|:-----------:|----------|-------------|
| **21** | 🔴 | CPU fallback lifetime | Rayon scope для гарантии lifetime |

### 1.2 Баги Python (Gemini Flash + лёгкий review)

#### [MODIFY] [pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)

| BUG | Критичность | Описание | Исправление |
|-----|:-----------:|----------|-------------|
| **12** | 🟡 | finally не останавливает eBPF | `stop()` + `os.close(fd)` в finally |
| **14** | 🟢 | `_active_ratio` → 0 | Нижний предел `max(0.3, ratio)` |

#### [MODIFY] [pytorch_ddp.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch_ddp.py)

| BUG | Критичность | Описание | Исправление |
|-----|:-----------:|----------|-------------|
| **16** | 🟡 | `holographic_ratio` без блокировки | Документирующий комментарий (DDP safe) |

### 1.3 Новые тесты (Gemini Flash)

| Файл | Тесты |
|------|-------|
| `test_serialization.py` | 7 тестов: pickle roundtrip для всех Dataset/Sampler, fork-safe, исключение eBPF/GPU полей |
| `test_ddp_sampler.py` | 5 тестов: детерминизм, no-overlap, full coverage, epoch rotation, drop_last |
| `test_hf_adapter.py` | 3 теста: load basic, bytes+data keys, empty archive |
| `test_pure_python.py` | 3 теста: read/write roundtrip, CRC validation, varint manifest |
| `test_gpu_ebpf_integration.py` | +2 теста: fd leak detection, GPU cache reset |

### 1.4 Документация (Gemini Flash)

- **changelog.md** → запись `[v2.0.1]`
- **ai_rules.md** → Правило 64 (минимальное тестовое покрытие)
- **nra_optimization_ideas.md** → обновить статус #24 Markov → `[x] ВЫПОЛНЕНО`
- **Cargo.toml** → version = "2.0.1"
- **Git** → `git tag v2.0.1`

### 1.5 Процедура завершения Фазы 1

```
1. Gemini Flash High → реализует все изменения
2. cargo test --workspace → все 102+ тестов проходят
3. pytest nra-python/tests/ → все тесты проходят
4. Claude Opus → полный code review изменённых файлов
5. Фиксация: git commit + git tag v2.0.1
```

---

## 🟢 ФАЗА 2: v2.1.0 — «Lensing + Markov Integration» [ВЫПОЛНЕНО]

> **Цель:** Интегрировать уже готовый код Gravitational Lensing (#16) и подтвердить полноту Markov Chain (#24).  
> **Исполнитель:** Gemini 2.5 Flash High  
> **Review:** Claude Opus — проверка интеграции Rust↔Python, корректность Hilbert-маппинга  
> **Почему Gemini справится:** Код уже написан (Rust 377 строк + Python 157 строк), нужна только интеграция через PyO3 и подключение в Dataset.

### 2.1 Gravitational Lensing (#16) — интеграция

**Факт: Код УЖЕ ГОТОВ, но НЕ подключён.**

#### [MODIFY] [lib.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/src/lib.rs)
- `#[pyfunction] fn compute_lensing_order(embeddings, grid_power) -> Vec<usize>` → Rust `lensing::compute_lensing_order`
- `#[pyfunction] fn repack_with_lensing(input, output, embedding_file)` → перепаковка по Hilbert-порядку

#### [MODIFY] [pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)
- Параметр `lensing_order: Optional[List[int]]` в Dataset
- Метод `enable_lensing(embeddings)` — вычисляет порядок через Rust

### 2.2 Markov Chain (#24) — подтверждение и тесты

**Факт: ПОЛНОСТЬЮ реализовано (Rust self_healing.rs:167-205, PyO3, pytorch.py:229-308). Нужно только:**
- Добавить тесты
- Обновить статус в nra_optimization_ideas.md

#### [NEW] Тесты
- `test_lensing.py` — 3 теста
- `test_markov_prefetch.py` — 4 теста

### 2.3 Документация
- **nra_optimization_ideas.md** → #16 → `[x] ВЫПОЛНЕНО (v2.1)`, #24 → `[x] ВЫПОЛНЕНО (v2.0)` (был готов раньше)
- **changelog.md** → запись `[v2.1.0]`
- **ai_rules.md** → Правило 65 (Lensing Layout для упаковки ML-датасетов)
- **Cargo.toml** → version = "2.1.0"
- **Git** → `git tag v2.1.0`

### 2.4 Процедура завершения
```
1. Gemini Flash High → PyO3 биндинги + Dataset интеграция + тесты
2. cargo test + pytest → всё проходит
3. Claude Opus → review интеграции, проверка Hilbert curve correctness
4. git commit + git tag v2.1.0
```

---

## 🔵 ФАЗА 3: v2.2.0 — «io_uring SQPOLL» [ВЫПОЛНЕНО]

> **Цель:** Активировать SQPOLL + Registered Buffers в существующем io_uring_reader.rs.  
> **Исполнитель:** Gemini 2.5 Flash High  
> **Review:** Claude Opus — **ОБЯЗАТЕЛЬНЫЙ** (kernel API, привилегии, security)  
> **Почему Opus review критичен:** Linux kernel API, CAP_SYS_ADMIN, RLIMIT_MEMLOCK — ошибки могут вызвать privilege escalation или kernel panic.

### 3.1 io_uring SQPOLL (#21)

**Факт: Базовый io_uring_reader.rs существует (146 строк), но использует простой `rio::new()` без SQPOLL.**

#### [MODIFY] [io_uring_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/io_uring_reader.rs)
1. `open_with_sqpoll(path, cpu_id)` — SQPOLL mode с fallback
2. Pre-allocated buffer pool (Registered Buffers)
3. Registered file descriptor
4. Feature flag: `[features] sqpoll = []`

#### [MODIFY] [beta_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs)
- Опция `use_io_uring: bool` в `BetaReader::open()`
- Fallback на mmap при ошибке

#### [MODIFY] [nra-core/Cargo.toml]
- Добавить зависимость `io-uring = "0.7"` (для raw SQPOLL, т.к. `rio` не поддерживает)
- Feature `sqpoll = ["io-uring"]`

#### [NEW] Тесты
- `test_io_uring_sqpoll.rs` — 3 теста (fallback, buffer reuse, concurrent reads)

### 3.2 Документация
- **nra_optimization_ideas.md** → #21 → `[x] ВЫПОЛНЕНО (v2.2)`
- **changelog.md** → запись `[v2.2.0]`
- **ai_rules.md** → Правило 66 (io_uring SQPOLL safety: capabilities, fallback)
- **Cargo.toml** → version = "2.2.0"
- **Git** → `git tag v2.2.0`

### 3.3 Процедура завершения
```
1. Gemini Flash High → SQPOLL реализация + registered buffers
2. cargo test (на macOS: fallback тесты)
3. Claude Opus → ОБЯЗАТЕЛЬНЫЙ review: kernel API safety, privilege handling, buffer lifetimes
4. git commit + git tag v2.2.0
```

---

## 🔵 ФАЗА 4: v2.3.0 — «Metamorphic Codec» [ВЫПОЛНЕНО]

> **Статус:** ✅ Выполнено  
> **Цель:** Полноценная горячая перепаковка с hybrid lazy подходом.  
> **Исполнитель:** Gemini 2.5 Flash High  
> **Review:** Claude Opus — проверка архитектуры фонового потока, thread safety  

### Решение по подходу: Hybrid Lazy

> [!IMPORTANT]
> **Почему hybrid lazy:** УТП NRA — zero-download streaming с минимальным footprint. Полная перепаковка 50 ГБ противоречит этому. Вместо этого:
> 1. **Lazy per-block:** При чтении блока в epoch 1 → фоновая перезапись этого блока в LZ4/raw в `.nra.hot`
> 2. **Epoch 2+:** Прозрачное чтение из hot-версии прочитанных блоков, fallback на оригинал для непрочитанных
> 3. **Опциональный full repack:** `create_hot_archive()` для полной перепаковки вручную
> 
> **Результат:** Диск = оригинал + только горячие блоки (~20-40% размера), скорость epoch 2+ на горячих блоках = +100-300%.

### 4.1 Metamorphic Codec (#25)

**Факт: `create_hot_archive()` и `optimize_archive_hot()` существуют как зародыш.**

#### [NEW] [metamorphic.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/metamorphic.py)
- `MetamorphicManager` — управление фоновой lazy-перепаковкой
- `on_block_read(block_offset, compressed_data)` — триггер: перепаковать этот блок в LZ4
- `is_block_hot(block_offset) -> bool`
- `read_hot_block(block_offset) -> bytes`
- Background thread pool для перепаковки без блокировки основного потока

#### [MODIFY] [pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)
- Параметр `auto_metamorphic: bool = False`
- Интеграция MetamorphicManager в `__getitem__` / `__iter__`
- Автопереключение на hot-блоки при `set_epoch(2+)`

#### [MODIFY] [beta_writer.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_writer.rs)
- Расширить `optimize_archive_hot()`: поддержка LZ4 hot-swap + Hilbert re-sort

#### [NEW] Тесты
- `test_metamorphic.py` — 3 теста

### 4.2 Документация
- **nra_optimization_ideas.md** → #25 → `[x] ВЫПОЛНЕНО (v2.3)`
- **changelog.md** → запись `[v2.3.0]`
- **ai_rules.md** → Правило 67 (Metamorphic Codec hybrid lazy strategy)
- **Cargo.toml** → version = "2.3.0"
- **Git** → `git tag v2.3.0`

### 4.3 Процедура завершения
```
1. Gemini Flash High → MetamorphicManager + integration + tests
2. cargo test + pytest
3. Claude Opus → review thread safety, disk I/O correctness
4. git commit + git tag v2.3.0
```

---

## 🟣 ФАЗА 5: v2.5.0 — «Thread-Based Workers» [ВЫПОЛНЕНО]

> **Цель:** Экспериментальный thread-based DataLoader для Python 3.13+ (Free-Threaded).  
> **Исполнитель:** Gemini 2.5 Flash High  
> **Review:** Claude Opus — **ОБЯЗАТЕЛЬНЫЙ** (GIL-free threading, data races, PyO3 thread safety)  
> **Статус:** `⚠️ EXPERIMENTAL` — не для production. Feature flag `nra[threaded]`.

### 5.1 Thread-Based Workers (#23)

#### [NEW] [threaded_loader.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/threaded_loader.py)
- `NRAThreadedDataLoader` — thread-based замена DataLoader
- `ThreadPoolExecutor` вместо `multiprocessing`
- Feature detection: `sys.flags.no_gil` (Python 3.13+)
- Fallback: автоматический стандартный `DataLoader` при GIL

#### [MODIFY] [pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)
- Метод `to_threaded_loader(batch_size, num_threads)`
- Thread-safe `__iter__` с `threading.Lock`

#### [NEW] Тесты
- `test_threaded_loader.py` — 3 теста (basic, consistency, nogil detection)

### 5.2 Документация
- **nra_optimization_ideas.md** → #23 → `[x] ВЫПОЛНЕНО (v2.5, EXPERIMENTAL)`
- **changelog.md** → запись `[v2.5.0]`
- **ai_rules.md** → Правило 68 (Thread Workers: experimental, Python 3.13+ only)
- **Cargo.toml** → version = "2.5.0"
- **Git** → `git tag v2.5.0`

### 5.3 Процедура завершения
```
1. Gemini Flash High → NRAThreadedDataLoader + integration + tests
2. pytest (skip tests if Python < 3.13)
3. Claude Opus → ОБЯЗАТЕЛЬНЫЙ review: thread safety, data races, PyO3 GIL
4. git commit + git tag v2.5.0
```

---

## 🔴 v3.0.0 — Дальний горизонт (ЗАРЕЗЕРВИРОВАНО)

> [!CAUTION]
> v3.0 — мажорная версия с breaking changes. Реализация — **после полного тестирования v2.x**.

| Компонент | Описание |
|-----------|----------|
| **`nra://` протокол** | URI-схема для адресации сущностей в облачных архивах |
| **NRA MCP Server** | Model Context Protocol — LLM агенты читают NRA |
| **NRA Manager Pro** | Десктопное GUI (Tauri) |
| **Semantic RAG Search** | Встроенный векторный индекс в манифест |
| **GPU Benchmarks** | E2E на A100/H100 с публикацией |

Будет описано в `ai_rules.md` Правило 60 (обновление) и `README_v2_draft.md` Roadmap.

---

## 📋 Зависимости между фазами

```mermaid
graph TD
    F1["ФАЗА 1 v2.0.1<br/>Стабилизация<br/>🟢 Gemini Flash"] --> F2["ФАЗА 2 v2.1.0<br/>Lensing + Markov<br/>🔵 Gemini Flash"]
    F1 --> F3["ФАЗА 3 v2.2.0<br/>io_uring SQPOLL<br/>🔵 Gemini Flash"]
    F2 --> F4["ФАЗА 4 v2.3.0<br/>Metamorphic<br/>🔵 Gemini Flash"]
    F3 --> F4
    F4 --> F5["ФАЗА 5 v2.5.0<br/>Thread Workers<br/>🟣 Gemini Flash"]
    F5 -.-> F6["v3.0.0<br/>ДАЛЬНИЙ"]
    
    R1["Opus Review"] -.-> F1
    R2["Opus Review"] -.-> F2
    R3["Opus Review<br/>⚠️ ОБЯЗАТЕЛЬНЫЙ"] -.-> F3
    R4["Opus Review"] -.-> F4
    R5["Opus Review<br/>⚠️ ОБЯЗАТЕЛЬНЫЙ"] -.-> F5
```

---

## ⏱️ Порядок выполнения СЕЙЧАС

**Фаза 1 запускается первой** — все остальные фазы заблокированы до её завершения.

Внутри Фазы 1:
1. Rust багфиксы (beta_reader.rs → lib.rs → gpu_decompress.rs)
2. Python багфиксы (pytorch.py → pytorch_ddp.py)
3. Новые тесты
4. Документация
5. `cargo test` + `pytest` → всё зелёное
6. Opus review
7. `git tag v2.0.1`

---

## 📊 Выводы из тестирования v2.5.0 и новые задачи до v3.0.0

На основе проведенных локальных и облачных (симуляция + Hugging Face) бенчмарков версии v2.5.0 мы выделили ключевые сильные стороны, слабые места и сформулировали гипотезы для оптимизации.

### 📈 Ключевые результаты и инсайты
1. **Thread-Based Workers (Threaded Loader)**:
   - *Результат*: производительность стандартного DataLoader ограничена **~300-575 FPS** из-за IPC и serialization overhead. NRAThreadedDataLoader в облачном стриминге обеспечивает **~1,700-1,900 FPS** за счёт потоков вместо процессов и кэширования блоков в RAM.
2. **Аудиоданные (Minds14)**:
   - *Результат*: Сжатие **3.37x**, скорость **9,759 FPS** против 49 FPS у конкурентов (**ускорение в 200 раз**).
3. **Оверхед B+Tree Lookahead на SSD**:
   - *Результат*: Использование `prefetch_lookahead=16` на локальных файлах замедляло чтение в 17 раз из-за постоянного переключения контекста потоков и блокировок манифеста. Отключение префетча для локальных файлов подняло скорость со 160 FPS до **106,000+ FPS**.
4. **Несовместимость схем манифеста (Hugging Face)**:
   - *Результат*: При стриминге `wikitext.nra` возникла ошибка совместимости: старая версия сериализовала SHA-256 хэши как hex-строки (64 байта), а версия v2.5.0 ожидает бинарный MsgPack (`[u8; 32]`).
5. **Голографическая обрезка структурированных данных (Holographic Read Truncation)**:
   - *Результат*: При стриминге по сети временные сетевые лаги могут приводить к тому, что коэффициент голографического баланса (holographic ratio) падает ниже 1.0, возвращая неполные сырые байты. Для бинарных структурированных данных (pickle/MsgPack) это приводит к мгновенной ошибке `pickle data was truncated`.
   - *Решение*: Введено принудительное отключение динамического голографического сжатия (`holographic_ratio=1.0` и `adaptive_relativistic_balance=False`) для структурированных файлов в бенчмарках.
6. **Мультипроцессорный конфликт Tokio/ureq сокетов при Fork**:
   - *Результат*: Использование стандартного PyTorch `DataLoader` с `num_workers > 0` в облачном стриминге вызывает ошибку `pickle data was truncated` или зависания. Это происходит из-за форка процессов, ломающего сокеты асинхронного Tokio/ureq рантайма в Rust, унаследованные от родительского процесса.
   - *Решение*: Использование `NRAThreadedDataLoader` или `num_workers=0` полностью обходит эту проблему.
7. **Блокировки и дедлоки Python Event Loop**:
   - *Результат*: Установка глобального таймаута через `socket.setdefaulttimeout()` переводит сокеты в блокирующий режим, что дедлочит внутренний event loop библиотеки `datasets`.
   - *Решение*: Удаление глобального таймаута сокетов и использование локальных таймаутов в клиенте.
8. **Сетевой оверхед глобального Shuffle**:
   - *Результат*: Глобальный shuffle при облачном стриминге выполняет до 64 Range-запросов на батч по сети, увеличивая латентность.
   - *Решение*: Использование `shuffle_mode="block_window"` (скользящее окно блоков) снижает количество запросов в ~30 раз, группируя запросы к блокам.

---

### 💡 Гипотезы и задачи до v3.0.0

Для устранения слабых мест и подготовки к релизу v3.0.0 мы внедрим следующие технические решения:

#### 1. Автоопределение Cloud/Local для префетчера
* **Проблема**: Ручное отключение `prefetch_lookahead` неудобно для пользователя.
* **Решение**: В конструкторе `NRAIterableDataset` и `NRAMapDataset` проверять `self.is_cloud`. Если источник локальный, автоматически переопределять `prefetch_lookahead = 0`, отключая фоновый поток префетча.

#### 2. Перенос Metamorphic Manager в Rust Core
* **Проблема**: Проверка горячих блоков (`.nra.hot`) в Python-коде добавляет накладные расходы I/O на мелких файлах (MNIST), снижая FPS.
* **Решение**: Перенести логику работы с кэшем горячих блоков из Python-класса `MetamorphicManager` напрямую в C++/Rust слой (`beta_reader.rs`). Проверка существования LZ4-блока на диске должна выполняться на уровне ядра чтения.

#### 3. Переход на нативные Rust Mutex для PyTorch Pickling
* **Проблема**: При сериализации Dataset для передачи в дочерние процессы PyTorch приходится вручную обнулять и пересоздавать Python `threading.Lock()`.
* **Решение**: Использовать `std::sync::Mutex` внутри PyO3-объектов. Rust-блокировка не требует сложной логики сериализации в Python и гарантирует thread safety на уровне C-API.

#### 4. Толерантный парсер манифеста
* **Проблема**: Несовместимость старых архивов с hex-хэшами (64 символа) и новых с бинарными MsgPack хэшами (`[u8; 32]`).
* **Решение**: В Rust-модуле десериализации манифеста реализовать кастомный десериализатор для поля контрольной суммы, который принимает как массив байт `[u8; 32]`, так и hex-строку, конвертируя её "на лету" в бинарный вид.

#### 5. Защита от голографической деградации структурированных блоков
* **Проблема**: Сетевые флуктуации не должны приводить к падению десериализации структурированных данных.
* **Решение**: В манифесте добавить флаг типа данных `is_structural: bool` (например, для MsgPack/Pickle/ProtocolBuffers). Если флаг активен, Rust-ядро должно игнорировать динамический `holographic_ratio` и всегда считывать блок на 100%, гарантируя целостность структуры.

#### 6. Автоматическая изоляция сокетов Tokio при Fork
* **Проблема**: Fork процесса дублирует файловые дескрипторы сокетов в дочерние процессы, нарушая целостность сетевых соединений.
* **Решение**: Встроить в PyO3 биндинги Rust Core детекцию смены PID процесса (`getpid()`). Если PID изменился относительно PID инициализации рантайма, Rust-ядро должно автоматически инвалидировать старые соединения, закрыть сокеты и прозрачно пересоздать Tokio Runtime в дочернем процессе.

#### 7. Использование Reentrant Lock в Rust-части
* **Проблема**: Замена `threading.Lock()` на `threading.RLock()` в Python API временно решила проблему повторного входа, но создает оверхед.
* **Решение**: Перенести все блокировки синхронизации чтения на сторону Rust с использованием `parking_lot::ReentrantMutex` для повышения производительности и безопасности.

---

## 🔧 v2.5.1 — Bugfixes и Code Quality (Claude Opus)

> **Статус:** ✅ Критические исправлены | 🔄 Улучшения для Gemini

### Исправлено (Claude Opus, 2026-06-17)

| # | Баг | Файл | Статус |
|---|-----|------|--------|
| 1 | NRACloudDataset — добавлен `_lock` (RLock) | `pytorch.py` | ✅ |
| 2 | io_uring buffer race — копирование ДО возврата буфера | `io_uring_reader.rs` | ✅ |
| 3 | async_reader — добавлена поддержка V6 varint manifest | `async_reader.rs` | ✅ |
| 4 | `println!` → `if cfg!(debug_assertions)` в GPU hot path | `gpu_decompress.rs` | ✅ |
| 5 | MetamorphicManager — TOCTOU fix + import fix | `metamorphic.py` | ✅ |
| 6 | Двойной `__del__` в NRAMapDataset — объединён | `pytorch.py` | ✅ |
| 7 | `__init__.py` version 2.3.0 → 2.5.0 | `__init__.py` | ✅ |
| 8 | Ложные 35K-45K FPS → реальные данные | отчёт + план | ✅ |

### Улучшения кода (для Gemini)

| # | Задача | Файл | Оценка |
|---|--------|------|--------|
| 1 | Рефакторинг ~500 строк дублирования V3/V4/V5/V6 парсинга | `beta_reader.rs` | 2 часа |
| 2 | O(N) → O(1) поиск блока по offset (HashMap) | `beta_reader.rs` | 30 мин |
| 3 | CRC32 → BLAKE3 дедупликация в Pure Python | `pure_python_reader.py` | 20 мин |
| 4 | `cache.clear()` → FIFO eviction (OrderedDict) | `pure_python_reader.py` | 20 мин |
| 5 | Расширить список сжатых расширений для CDC bypass | `dedup.rs` | 5 мин |
| 6 | Вычисляемый offset вместо хардкода 4160 | `shm_cache.rs` | 10 мин |
| 7 | Pure-Python `shard_block_window` — реальная реализация | `pure_python_reader.py` | 40 мин |

---

## 📊 Объективный бенчмарк v2

> **Цель:** Максимально честный, воспроизводимый бенчмарк на реальных данных  
> **Исполнитель:** Gemini Flash  
> **Ревьюер:** Claude Opus

### Принципы

1. **Никаких hardcoded чисел** — все выводы вычисляются из `results[]`
2. **5 разнообразных датасетов** — от 50 MB до 1.5 GB
3. **3 прогона** каждой конфигурации — среднее ± std
4. **Раздельный замер** Data Loading FPS vs E2E Training FPS
5. **Ablation study** — влияние каждой фичи по отдельности
6. **Изоляция кэша** — между прогонами чистить OS page cache

### Датасеты

| # | Датасет | Тип | Размер | Цель |
|---|---------|-----|--------|------|
| 1 | **MNIST** | Мелкие PNG (28x28) | ~50 MB | Базовый, уже на HF |
| 2 | **CIFAR-10** | Средние картинки (32x32) | ~170 MB | Средние данные |
| 3 | **WikiText-103** | Текст (длинные документы) | ~500 MB | Текстовые данные |
| 4 | **Common Voice (subset)** | Аудио (MP3 → WAV) | ~1 GB | **Не влезает в RAM-кэш** |
| 5 | **ImageNet-1K (10K subset)** | JPEG (224x224) | ~1.5 GB | Стресс-тест сети |

### Конфигурации

| Конкурент | NRA Base | NRA+Markov | NRA+Threaded | NRA+Meta | NRA Full |
|-----------|----------|------------|-------------|----------|----------|
| HF Streaming | prefetch=0 | prefetch=16 | threaded=4 | meta=True | ALL ON |
| WebDataset HTTP | meta=False | meta=False | meta=False | threaded=4 | ALL ON |

### Ablation Study (влияние каждой фичи)

| Фича | Вкл/Выкл | Цель |
|------|----------|------|
| Prefetch (Markov) | ±16 | Влияние упреждающего стриминга |
| Metamorphic Codec | ±hot cache | Влияние SSD-кэширования |
| Threaded Loader | ±4 threads | Влияние потоков vs процессов |
| Block Window Shuffle | ±1024 | Влияние группировки сетевых запросов |
| Lensing (Hilbert) | ±PCA sort | Влияние семантической сортировки |

### Метрики

| Метрика | Как замерять |
|---------|-------------|
| Data Loading FPS | `time.perf_counter()` только на `next(iterator)` |
| E2E Training FPS | Полный цикл forward+backward+optimizer |
| Init Time | От создания loader до первого батча |
| Archive Size | `os.path.getsize()` |
| Pack Speed | MB/s при упаковке из сырых данных |
| Peak RAM | `resource.getrusage(RUSAGE_SELF).ru_maxrss` |

### Формат отчёта

Файл: `~/Desktop/NRA_Benchmark_v2_{date}_{version}.md`

Содержимое:
1. Параметры эксперимента (железо, версия, датасеты)
2. Таблица размеров архивов (NRA vs TAR vs Parquet)
3. Таблица скорости упаковки/распаковки
4. Сравнительная таблица обучения (mean ± std)
5. Ablation study (дельта FPS от каждой фичи)
6. **Честные выводы** — где NRA лучше, где хуже, почему
7. **Рекомендации** — какие фичи включать для каких данных

---

## 📊 Результаты и инсайты бенчмарка v2.5.1 на macOS (18.06.2026)

### 📈 Фактические данные и выводы
- **Объективные результаты**:
  - `NRA Full Stack` продемонстрировал колоссальное превосходство над WebDataset HTTP и HF Streaming на горячих эпохах:
    - **MNIST**: **~34,600 FPS** против 387 FPS у WebDataset.
    - **CIFAR-10**: **~34,600 FPS** против 350 FPS у WebDataset.
    - **Speech Commands**: **~7,100 FPS** против **4.7 FPS** у WebDataset HTTP (ускорение в **1500 раз**!). Это подтверждает, что устранение IPC и оверхедов сериализации PyTorch воркеров процессов дает гигантский буст на сложных/аудио типах данных за счет использования потоков (Thread Workers).
- **Выявленные ограничения (Honest Constraints)**:
  - **Init Time Latency**: Время инициализации в облаке составляет 30–150 сек (до 357 сек на Imagenette) из-за последовательной закачки и разбора индекса манифеста. WebDataset инициализируется за 2–3 сек.
  - **Сетевой оверхед (Zero-Download Paradox)**: Из-за фиксированного размера блоков (4 MB) при глобальном случайном перемешивании (`global shuffle`) клиент скачивает целые блоки ради единичных файлов. На CIFAR-10 NRA скачал 623.5 MB вместо 106.3 MB у WebDataset.
  - **Инцидент Cache Thrashing на Imagenette (530 MB)**:
    - При превышении размера датасета над размером RAM-кэша блоков (`MAX_CACHED_BLOCKS = 64` $\approx$ 256 MB) алгоритм LRU вымывает нужные блоки. В результате для прогона Imagenette (530 MB) NRA Base скачал **~6.5 GB** избыточного трафика, снизив FPS до критического уровня и растянув время запуска до 40 минут.
    - Этот инцидент доказывает необходимость использования `NRA + Metamorphic` (локального дискового кэша) и скользящего `block_window` перемешивания.

---

## 🔮 Пошаговый вектор развития: Снятие ограничений и архитектурный план

## 🔴 ФАЗА 0: v2.6.0 — «Доверие» [В РАБОТЕ]

> **Статус:** 🟡 Неделя 1 завершена, Неделя 2 впереди  
> **Основа:** 5 раундов критики GLM 5.2 + code review + анализ кода  
> **Принцип:** Никаких фич до доказуемого доверия к числам  
> **North Star:** Cloud Random Access для гетерогенных медиа-датасетов (jpg + wav + json + parquet)

### Почему Фаза 0

> [!IMPORTANT]
> GLM 5.2 выявил системную проблему: проект обещает больше, чем может измерить.
> Все предыдущие фазы добавляли фичи. Фаза 0 — первая, которая фиксит доверие.
> **Никакие фичи не едут до v2.6.0.**

### 0.1 Корневой диагноз — 5 проблем

| # | Проблема | Файл | Симптом | Корень |
|---|----------|------|---------|--------|
| 1 | Prefetch без dedup | `async_reader.rs:452-461` | 2.8x трафик на Imagenette cold | `tokio::spawn` без проверки cache/in-flight |
| 2 | Sequential fallback | `pytorch.py:442-448, 747-752` | Cache thrashing при shuffle | `ids[(idx+i) % total]` гарантированно промахивается |
| 3 | Hardcoded 4MB в stream/delta | `stream_writer.rs:24`, `delta.rs:26` | Adaptive block size не распространён | `const SOLID_BLOCK_SIZE = 4 * 1024 * 1024` |
| 4 | Безусловное «прирост» в бенчмарке | `benchmark_v2.py:376-383` | Пишет «прирост» при регрессии | Нет проверки знака дельты |
| 5 | Методология бенчмарка | `benchmark_v2.py` | 1 прогон, без warm-up, нет IQR | Ненадёжная статистика |

### 0.2 Реализованные фиксы (Неделя 1) ✅

#### Fix 1: in_flight dedup в prefetch_blocks ✅
- **Файл:** [async_reader.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/async_reader.rs)
- **Что:** Добавлен `in_flight: Mutex<HashSet<u64>>` в `AsyncBetaReader`
- **Паттерн:** Скопирован с рабочего local-пути [beta_reader.rs:1607-1621](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/beta_reader.rs#L1607-L1621)
- **Ключевое решение:** `try_lock()` с fallback=skip (не `blocking_lock` — Tokio-антипаттерн в non-async контексте)
- **Тест:** `cargo test -p nra-core` — 102 passed, 0 failed
- **Acceptance:** Нет дублированных HTTP Range запросов на один offset

#### Fix 2: убран sequential fallback ✅
- **Файл:** [pytorch.py](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-python/nra_datasets/pytorch.py)
- **Что:** При пустом Markov (epoch 1) prefetch не вызывается
- **Затронуты:** `NRAMapDataset.__getitem__` (L442-448), `NRACloudDataset.__getitem__` (L747-752)
- **Обоснование:** При shuffle `ids[(idx+i) % total]` гарантированно промахивается, загрязняя кэш

#### Fix 3: знак дельты в benchmark ✅
- **Файл:** `benchmark_v2.py`
- **Что:** `if delta_pct >= 0: "прирост" else: "РЕГРЕССИЯ"` + аналогично для ratio

#### Fix 4: adaptive block_size в StreamBetaWriter ✅
- **Файл:** [stream_writer.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/stream_writer.rs)
- **Что:** `SOLID_BLOCK_SIZE` → `DEFAULT_SOLID_BLOCK_SIZE` + конструктор `new_with_block_size()`
- **Backward compatible:** `new()` делегирует с дефолтным 4MB

#### Fix 5: adaptive block_size в delta writer ✅
- **Файл:** [delta.rs](file:///Users/stanislav/Desktop/проекты/NRA/nra/nra-core/src/delta.rs)
- **Что:** `delta_pack_with_block_size()` + backward compatible `delta_pack()`

#### Fix 6: benchmark harness — 7 runs, warm-up, IQR ✅
- **Файл:** `benchmark_v2.py`
- **Что:**
  - `NUM_RUNS = 7` (было 3)
  - Warm-up прогон (excluded from stats)
  - IQR outlier filtering
  - Per-run values в отчёте (traceability)
  - `get_stats_runs()` + `iqr_filter()` во всех секциях
  - Version bumped to v2.6.0

#### README de-marketing pass #1 ✅
- **Файл:** [README.md](file:///Users/stanislav/Desktop/проекты/NRA/nra/README.md)
- **Убрано:** Zero-Download, 1265x, 1500x, 118 450+ FPS, radar chart, "Legacy Formats Are Dead", Photon Pipeline
- **Переименовано:** Gravitational Lensing → Hilbert Sort, Metamorphic Codec → Hot Cache, Holographic → SHM Cache
- **Acceptance:** `grep -ci "zero-download|1265x|gravitational|metamorphic|holographic|photon" README.md` → **0**

### 0.3 Задачи Недели 2 (ожидают выполнения)

#### Гетерогенный датасет
- Создать mixed-архив: ~500 сэмплов с image (JPEG) + caption (text) + audio (WAV)
- Добавить как 6-й датасет в benchmark
- **Зачем:** North Star — «jpg+wav+json+parquet mixed». Ни один текущий датасет не тестирует это.

#### Полный прогон бенчмарка v2
- 7 runs × 6 датасетов × 7 конфигураций
- Per-run values, cold/hot таблицы, IQR

#### HF 0.0 FPS — отдельное расследование
- Шаг 1: запустить HF Streaming на Speech + Imagenette отдельно
- Шаг 2: если падает — найти причину
- Шаг 3: либо починить, либо явно исключить с объяснением
- **Acceptance:** «HF работает на X из Y» ИЛИ «HF исключён, причина: [конкретная]»

#### README рерайт #2
- Вставить честные числа из нового бенчмарка
- **Зависимость:** Завершение прогона бенчмарка

#### Документация
- `ai_rules.md`: правила prefetch dedup, запрет sequential fallback, ячейка-источник для чисел
- `CHANGELOG.md` v2.6.0
- Version bump: `Cargo.toml`, `__init__.py`
- `git tag -a v2.6.0`

### 0.4 Критерии успеха v2.6.0

| Метрика | Было | Цель |
|---------|------|------|
| Cold traffic / archive size (Imagenette) | 2.8x | ≤ 1.3x |
| Markov hot FPS vs Base hot FPS | -64.4% | **≥ +10%** |
| Benchmark runs | 1 | 7 с IQR |
| README «Zero-Download» mentions | ~5 | 0 |
| Космические названия в README | 4 | 0 |
| HF Streaming | 0.0 FPS (crash) | Работает ИЛИ явно excluded |
| Гетерогенный датасет | отсутствует | 1 mixed |
| Per-run values в отчёте | нет | да |

### 0.5 Разбор критики GLM — вердикт

#### ✅ GLM прав (принято)
| Пункт | Действие |
|-------|----------|
| Fix 1+4 конфликт (blocking_lock) | Объединено в один фикс с try_lock |
| Phase 0 перед фичами | v2.6 = только фиксы |
| Одна ниша (cloud random access) | Принято как North Star |
| Убить космические названия | Переименовано |
| README de-marketing | Выполнено |

#### ❌ GLM ошибается
| Пункт | Факт |
|-------|------|
| «`get_all_samples().data` — галлюцинация» | API верифицирован запуском: datasets 4.8.5 + torchcodec |
| «Adaptive block size не работает» | Реализован в beta_writer.rs:214, бенчмарк-архивы через BetaWriter → adaptive активен |

#### ⚠️ Частично прав
| Пункт | Корректировка |
|-------|---------------|
| Semantic dedup — единственная ставка | Согласен, но не в v2.6 (Фаза 2) |
| Убить GUI/FUSE/MCP | Заморожено, не удалено |

---

### 🧊 Замороженные модули (не удалены)

| Модуль | Статус | Причина |
|--------|--------|--------|
| NRA Manager Pro (GUI) | 🧊 | Преждевременная экосистема |
| FUSE mount | 🧊 | Не нужен для core ниши |
| NRA Registry / `nra://` | 🧊 | Нет пользователей |
| MCP / RAG | 🧊 | Buzzword-driven development |
| Tensor codec (v3.0) | 🧊 | Нет доверия к числам → нет смысла |

---

## 🔵 v3.0.0 — Архитектурный фикс (после v2.6.0)

> **Статус:** 🔮 Запланировано  
> **Зависимость:** v2.6.0 (числам можно верить)

### Двухуровневый layout
```
Block Group (16–64 MB)     ← сжатие, linear streaming
  └─ Chunk (64–512 KB)     ← адресуемый random-access юнит
```
Лечит trade-off: большой блок = плохой random / малый блок = плохая компрессия.

### Semantic Dedup (одна ставка)
Byte-level CDC dedup уже есть. Следующий шаг — perceptual hash для true-duplicates. Opt-in, безопасно, измеримо.

### Paper
«Random-access cloud archives for multimodal ML: layout, prefetch, dedup» — академическая легитимность.

