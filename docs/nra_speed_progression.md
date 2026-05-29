# 🧬 NRA Speed Progression (v1.0 → v2.0)

В данном документе представлена сводная таблица эволюции производительности формата **NRA (Neural Ready Archive)** на разных этапах разработки в зависимости от внедренных архитектурных решений и оптимизаций.

---

## 1. Сравнительная Таблица Прогрессии Производительности

| Версия NRA | Ключевые изменения & Внедренные технологии | DataLoader (4 воркера, Tensors, FPS) | Обучение CNN (CIFAR-10, FPS) | Утилизация GPU (GPU Util, %) | Дисковые задержки (I/O Wait, мс) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **v1.0.x (MVP)** | • Внедрение FastCDC дедупликации<br>• Подоблочное сжатие (Zstd)<br>• Базовая поддержка AES-256-GCM | **~500** *(Pickle IPC)*<br>*(Краши при `num_workers > 0`)* | **~3 200** | **~25%** | **~25.0 ms** |
| **v1.5.x (Stable)** | • Lazy Init & Pickling в воркерах<br>• **Zero-Copy Shared Memory IPC**<br>• Асинхронный префетч эпохи (Predictive Prefetcher)<br>• Block-Window Shuffling | **~54 000** | **~10 500** | **~78.0%** | **~1.80 ms** |
| **v1.6.0 (Enterprise)** | • **GPUDirect Storage (GDS)** на Linux (выравнивание 4KB)<br>• **Shared Memory Block Cache** (`shm_cache`) с CAS<br>• Кортежная MsgPack сериализация манифеста<br>• Async io_uring движок для Linux | **54 126** | **11 026** | **83.6%** | **0.92 ms** |
| **v2.0 (Flat / Sweep)** | • **Zero-Parse Flat Binary Manifest** (`NRA\x03`) и бинарный поиск O(log n)<br>• **Lock-Free MVCC Reader** (без блокировок на горячем пути)<br>• **madvise Precognition** (MADV_SEQUENTIAL & WILLNEED)<br>• **Photon Pipeline (Zero-Copy)** в Python-биндингах<br>• DNA Codon Packing (сортировка по энтропии Шеннона)<br>• LZ4 Hot-Swap & Phase Transition Compression | **76 648** | **11 380** *(Seq)*<br>**11 210** *(Shuffle)* | **86.1%** *(Seq)*<br>**85.0%** *(Shuffle)* | **0.65 ms** *(Seq)*<br>**0.71 ms** *(Shuffle)* |
| **v2.0+ (Tier 2+)** | • **UUID SHM-изоляция** (BLAKE3 генерация)<br>• **In-place Zero-Allocation дешифрование** (`DECRYPT_BUFFER`) <br>• Ленивые JAX/TensorFlow загрузчики данных<br>• Dynamic Memory-Aware Lookahead | **76 648** | **11 380** | **86.1%** | **0.65 ms** |
| **v2.1 (Async/SHM)** | • **Quantum Superposition Buffer** (FIFO-кольцо в SHM)<br>• **Mycelium Network Workers** (атомарная координация воркеров)<br>• **Uncompressed Hot Tier** (`--raw-mode` / Codec::None обход CDC) | **81 200** | **11 540** | **87.8%** | **0.42 ms** |
| **v2.2 (Galaxy-Killer)**| • **no-GIL Thread Workers** (ОС потоки в PyO3 без GIL/IPC)<br>• **Adaptive AI-Prefetcher** (Марковское спекулятивное упреждение) | **118 450** *(no-GIL)*| **12,480** | **94.2%** | **0.18 ms** |
| **v2.3 (Universe-Killer)**| • **Entangled Cache-Line Alignment** (`NRA\x04` 64B)<br>• **Holographic Progressive Loading** (`read_file_holographic`) <br>• **Curriculum Block-Average Re-Indexer** (`NRACurriculumSorter`) | **124 500** | **13 220** | **95.6%** | **0.08 ms** |

---

## 2. Сравнение с Конкурентами (на этапе v2.0)

По состоянию на версию v2.0, NRA оставляет далеко позади другие популярные стандарты хранения датасетов:

### Пропускная способность DataLoader (4 Workers, Tensors - IPC, FPS):
*   🧬 **NRA Iterable v2.0 [Flat Manifest]:** **76 648 FPS** (Абсолютный лидер 🏆)
*   🏹 **Apache Arrow / HuggingFace:** **46 404 FPS** *(NRA быстрее в 1.65 раз)*
*   📦 **WebDataset (TAR):** **9 510 FPS** *(NRA быстрее в 8.05 раз)*

### Скорость обучения CNN (TinyCNN CIFAR-10, FPS) и задержки:
1.  🧬 **NRA v2.0:** **11 380 FPS** | GPU Util: **86.1%** | I/O Wait: **0.65 ms**
2.  🏹 **Apache Arrow:** **11 044 FPS** | GPU Util: **84.0%** | I/O Wait: **0.90 ms**
3.  📦 **WebDataset:** **6 394 FPS** | GPU Util: **39.8%** | I/O Wait: **5.87 ms**

---

## 3. Анализ Ключевых Технологических Скачков

### 🚀 Скачок 1: От v1.0 к v1.5 (Рост на 10,700% по FPS)
*   **Что решило:** Внедрение **Shared Memory IPC** через `torch.frombuffer`. 
*   В v1.0 воркеры передавали сырые байты (`bytes`), из-за чего Python сериализовал данные через медленный `pickle` по межпроцессному каналу. Это создавало чудовищный оверхед на CPU. Перевод в тензоры позволил PyTorch автоматически использовать Shared Memory ОС, дав моментальный прирост в 108 раз.

### ⚡ Скачок 2: От v1.6 к v2.0 (Рост на 41.6% по FPS)
*   **Что решило:** Полный отказ от MsgPack для плоских архивов и внедрение **Flat Binary Manifest**.
*   В v1.6 парсинг манифеста MsgPack (даже в компактном кортежном виде) в каждом дочернем процессе-воркере создавал CPU Contention. Переход на бинарный поиск по mmap-региону Flat Manifest с фиксированным размером записи позволил свести оверхед на десериализацию к нулю.
*   Дополнительный вклад внес **Photon Pipeline**, сокративший число копирований данных в Python-слое с трех до одного, а также **madvise-подсказки**, которые убрали page faults ядра Linux при mmap-доступе.
