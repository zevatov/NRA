<div align="center">
  <h1>🧬 NRA (Neural Ready Archive)</h1>
  <p><b>Формат данных 21 века для эпохи ИИ. Забудьте про <code>tar.gz</code> и <code>zip</code>.</b></p>

  **🌐 Language / Язык: [English](README.md) | [Русский](README_RU.md)**

  [![PyPI version](https://img.shields.io/pypi/v/nra.svg)](https://pypi.org/project/nra/)
  [![PyPI - Version](https://img.shields.io/badge/latest-2.6.0-brightgreen)](https://pypi.org/project/nra/2.6.0/)
  [![Rust](https://img.shields.io/badge/rust-1.80+-blue.svg)](https://www.rust-lang.org)
  [![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
  [![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-Datasets-yellow)](https://huggingface.co/datasets/zevatov/nra-benchmarks)
</div>

<div align="center">
  <img src="docs/assets/demo_ru.gif" alt="NRA Cloud Streaming Demo" width="800"/>
</div>

<br/>

Традиционные архиваторы (`ZIP`, `Tar.gz`) создавались в 90-х годах для дискет. Сегодня они являются главным **бутылочным горлышком** IT-инфраструктуры. Они заставляют вас скачивать 500 ГБ датасеты целиком, не умеют читать файлы из облака по частям и заставляют дорогие видеокарты (GPU) простаивать в ожидании данных.

**NRA (Neural Ready Archive)** — это бинарный формат нового поколения. Он объединяет энтерпрайз-дедупликацию, сверхбыстрое сжатие Zstd и B+ Tree индексы, чтобы вы могли обучать нейросети прямо из публичного облака.

---

## ⚡ Почему старые форматы мертвы? (Наши Бенчмарки)

Мы провели стресс-тест на 60,000 мелких файлов (CIFAR-10) на Mac OS:

| Формат | Время Упаковки | Скорость "Холодного Старта" (Стриминг) |
| :--- | :---: | :---: |
| 🛑 **Tar.gz** | 38.0 секунд | ~30 минут (Требует полного скачивания) |
| 🛑 **ZIP** | 13.4 секунд | Невозможно (Скачивание целиком) |
| 🏆 **NRA** | **3.3 секунды** (в 11.5x быстрее) | **10-40 секунд** (Скачивание и разбор манифеста) |

NRA выжимает 100% из всех ядер вашего процессора (благодаря Rust Rayon) и склеивает файлы в 4-мегабайтные Solid-блоки, обеспечивая мгновенный случайный доступ O(1).

<div align="center">
  <img src="docs/assets/archiver_benchmark_ru.png" alt="Archiver Benchmark" width="800"/>
</div>

---

## 🏆 Конкурентный Радар: NRA против Всех

NRA v2.5.2 — **единственный** формат, который набирает максимум по **всем** техническим параметрам: Cloud Streaming, Random Access, PyTorch Integration, Шифрование, Дедупликация и Отказоустойчивость.

<div align="center">
  <img src="docs/assets/radar_ru.png" alt="Competitive Radar" width="700"/>
</div>

> **Подробнее:** [Полный Технический Whitepaper](docs/nra_whitepaper_ru.md) с 8 графиками бенчмарков.

---

## 📊 Бенчмарки облачного стриминга (v2.6.0)

Мы оценили производительность NRA на удаленном облачном архиве, размещенном на Hugging Face, с использованием клиента на macOS. Все приведенные ниже данные верифицированы в официальном отчете о бенчмарке: [NRA_Benchmark_v2_2026_06_18_v2.6.0.md](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md).

### 1. Сравнение размеров архивов (Сжатие)
Встроенная дедупликация (CDC) и сжатие Zstd значительно уменьшают объем датасета.
* MNIST: **17.32 MB** против TAR **117.20 MB** (сжатие до 0.148x)
* CIFAR-10: **113.18 MB** против TAR **194.41 MB** (сжатие до 0.582x)
* Speech Commands: **44.49 MB** против TAR **148.38 MB** (сжатие до 0.300x)
* Imagenette: **505.78 MB** против TAR **514.50 MB** (сжатие до 0.983x)
* Смешанный датасет (Mixed): **43.47 MB** против TAR **135.36 MB** (сжатие до 0.321x)
*(Источник: [Сравнение размеров](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md#L9-L16))*

### 2. Чистая производительность I/O (Imagenette, Эпоха 1 против Эпохи 2)
Сравнение пропускной способности загрузки батчей (FPS) между «холодной» фазой (сетевой стриминг) и «горячей» фазой (кэш в RAM).
* **WebDataset HTTP**: Холодная: **52.9 ± 22.8 FPS** | Горячая: **51.0 ± 44.7 FPS**
* **NRA Base (без префетча)**: Холодная: **41.5 ± 6.7 FPS** | Горячая: **16605.5 ± 2400.9 FPS** (ускорение в 325.6x на горячую)
* **NRA + Markov (prefetch=16)**: Холодная: **48.7 ± 9.0 FPS** (спекулятивный префетч дает **+17.3%** ускорения на холодную) | Горячая: **21474.3 ± 1249.7 FPS**
* **NRA Full Stack**: Холодная: **51.0 ± 23.2 FPS** | Горячая: **16406.4 ± 703.9 FPS**
*(Источник: [Таблица производительности I/O](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md#L20-L28))*

### 3. Потребление сетевого трафика (Imagenette)
Суммарный объем переданных данных по сети за одну эпоху обучения.
* **WebDataset HTTP**: Холодная: **600.3 MB** | Горячая: **618.8 MB** (каждую эпоху заново скачивает tar-архив целиком)
* **NRA Base (без префетча)**: Холодная: **737.2 MB** | Горячая: **0.2 MB** (локальный кэш блоков экономит 99.9% трафика)
* **NRA + Markov (prefetch=16)**: Холодная: **1026.3 MB** (оверхед на избыточный префетч) | Горячая: **2.5 MB**
* **NRA Full Stack**: Холодная: **1004.0 MB** | Горячая: **3.5 MB**
*(Источник: [Таблица потребления трафика](file:///Users/stanislav/Desktop/NRA_Benchmark_v2_2026_06_18_v2.6.0.md#L385-L393))*

---

## 🚀 Попробуй Прямо Сейчас: Обучение без Скачивания

<div align="center">
  <img src="docs/assets/demo_train_ru.gif" alt="PyTorch Training from Cloud" width="800"/>
</div>

### Вариант 1: Используй наш готовый NRA-датасет на Hugging Face

Мы разместили предобработанный CIFAR-10 в формате `.nra` на Hugging Face. **Обучи модель прямо сейчас с помощью On-Demand Cloud Streaming:**

```bash
pip install nra torch torchvision Pillow
```

```python
import io, torch
from PIL import Image
from torchvision import transforms
from nra_datasets.pytorch import NRAMapDataset
from torch.utils.data import DataLoader

def transform_fn(raw_bytes):
    img = Image.open(io.BytesIO(raw_bytes)).convert('RGB')
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])(img)

# Датасет 5 ГБ, 101,000 изображений — стриминг прямо из Hugging Face
dataset = NRAMapDataset(
    "https://huggingface.co/datasets/zevatov/nra-benchmarks/resolve/main/food-101.nra",
    transform=transform_fn,
    filter_ext=".jpg",
)
loader = DataLoader(dataset, batch_size=32, num_workers=4, shuffle=True)

for batch in loader:
    pass
```
```

> 🤗 **Все бенчмарк-датасеты на Hugging Face:** [**zevatov/nra-benchmarks**](https://huggingface.co/datasets/zevatov/nra-benchmarks) — Food-101, Wikitext, Pokemon, Minds14, GPT-2, Synthetic

### Вариант 2: Конвертируй ЛЮБОЙ существующий датасет на лету

<div align="center">
  <img src="docs/assets/demo_convert_ru.gif" alt="Convert tar.gz to NRA" width="800"/>
</div>

У вас уже есть `tar.gz` или `zip` на Hugging Face (или S3)? NRA может **конвертировать его в прямом эфире** и стримить результат — всё равно быстрее, чем скачивать оригинал:

```bash
# Конвертация tar.gz → NRA за 1-3 секунды (Zero-Disk I/O, чисто в RAM)
nra-cli convert --input dataset.tar.gz --output dataset.nra

# Затем стрим прямо из облака
python examples/stream_from_cloud.py --url https://your-server.com/dataset.nra
```

<div align="center">
  <img src="docs/assets/end_to_end_migration_ru.png" alt="Cold Start: Распаковка на диск vs NRA Zero-Disk" width="800"/>
</div>

> Конвертация `Tar.gz → NRA` занимает **0.71 секунды** против **8.35 секунд** распаковки на SSD. Это **в 11 раз быстрее**, и вы ни разу не касаетесь файловой системы.

---

## 🏗️ Как работает Облачная Архитектура (Zero-Disk I/O)

```mermaid
sequenceDiagram
    participant PT as PyTorch (Python)
    participant Core as NRA Core (Rust)
    participant S3 as HuggingFace / S3
    
    PT->>Core: Дай файл "image_99.png"
    Note over Core: B+ Tree поиск по манифесту (O(1))
    Core->>S3: HTTP GET (Range: bytes=4000-8000)
    S3-->>Core: Возвращает сжатый 4MB Solid-блок
    Note over Core: Zstd Декомпрессия в ОЗУ
    Core-->>PT: Возвращает байты (Zero-Disk I/O)
    Note over PT: GPU сразу получает тензор
```

---

## 👔 Полный переход на формат (Плюсы и Минусы)

Зачем переводить вашу компанию на NRA?

### ✅ Плюсы (Почему это выгодно бизнесу)
- **Нулевой простой GPU:** Видеокарты за $30,000 больше не ждут жесткий диск. Данные скармливаются напрямую в память со скоростью процессора.
- **Экономия на S3 Storage:** Благодаря встроенной дедупликации (CDC), форки ваших LLM-моделей и бекапы будут занимать на 80% меньше места.
- **Мгновенная конвертация:** Перегонка старых архивов (`ZIP -> NRA` или `Tar.gz -> NRA`) происходит "на лету" в кэше процессора за 1-3 секунды.
- **Безопасность:** Встроенное AES-256-GCM шифрование энтерпрайз-уровня.

### ❌ Минусы (Честно)
- **Отсутствие нативной ОС интеграции:** Вы не сможете открыть `.nra` двойным кликом на компьютере бухгалтера (пока что).
- **Разовая конвертация:** Тяжелые `7z` и `RAR` архивы придется один раз распаковать на диск, чтобы упаковать в NRA (из-за проприетарных алгоритмов). Но вы делаете это один раз в жизни!

---

## 🛠️ Экосистема NRA

Мы создали полный набор инструментов для интеграции:

1. **Python SDK ([`pip install nra`](https://pypi.org/project/nra/)):** Интеграция в PyTorch и TensorFlow.
2. **NRA CLI (`cargo install nra-cli`):** Консольная утилита для серверов. Упаковка, распаковка, стриминг, **верификация** (`verify-beta`) и push на реестр.
3. **NRA GUI:** Элегантное настольное приложение (Windows/Mac/Linux) для визуального управления архивами. *(Сейчас в разработке: [zevatov/nra-manager-pro](https://github.com/zevatov/nra-manager-pro))*
4. **FUSE Mount:** Монтируйте `.nra` архивы как обычные виртуальные флешки прямо в файловую систему (`nra-cli mount`).
5. **🤗 Hugging Face Бенчмарки:** [zevatov/nra-benchmarks](https://huggingface.co/datasets/zevatov/nra-benchmarks) — готовые NRA-датасеты (Food-101, Wikitext, Pokemon, Minds14, GPT-2) для мгновенного облачного обучения.

---

## 🗺️ Дорожная карта (Roadmap)

| Milestone | Статус | Описание |
|-----------|--------|-------------|
| **v2.0.0** Base | ✅ Выпущено | Сжатие Solid-block Zstd, B+ Tree / Flat Binary манифест, CDC дедупликация, шифрование AES-256-GCM |
| **v2.0.1** Stabilization | ✅ Выпущено | Python SDK (CloudArchive, PyTorch DataLoader), CLI, дельта-обновления |
| **v2.1.0** Hilbert Sort + Markov | ✅ Выпущено | Упорядочивание файлов по кривой Гильберта, спекулятивный префетч на цепях Маркова, кольцевой буфер SHM |
| **v2.2.0** io_uring SQPOLL | ✅ Выпущено | Поддержка Linux io_uring в режиме SQPOLL, зарегистрированные буферы и файлы |
| **v2.3.0** Hot Cache | ✅ Выпущено | Пересборка горячего кэша на SSD (Zstd → raw), прогрессивная загрузка |
| **v2.5.0** Thread Workers | ✅ Выпущено | Потоковые воркеры на Free-Threaded Python 3.13+ (no-GIL) |
| **v2.6.0** Trust | ✅ Выпущено | Исправление дедупликации prefetch, аудит методологии бенчмарков, демаркетизация |
| **v3.0.0** Architecture | 🔮 Planned | Двухуровневая разметка блоков (Block Group + Chunk), семантическая дедупликация |

---

## 📚 Глубокая документация проекта

Заинтересовались архитектурой под капотом? Изучите наши детальные отчеты в [Официальном Репозитории (zevatov/NRA)](https://github.com/zevatov/NRA):

- 📄 **[Technical Whitepaper (EN)](docs/nra_whitepaper.md)** — PyTorch throughput charts, Mmap tensor mechanisms, competitive benchmarks.
- 📄 **[Технический Whitepaper (RU)](docs/nra_whitepaper_ru.md)** — Полная русская версия с детальным анализом.
- 📊 **[Отчёт по архиваторам](docs/GENERAL_ARCHIVING_REPORT_RU.md)** — Как NRA уничтожает ZIP, 7z и RAR в повседневных задачах и бэкапах серверов.
- 🛠 **[Developer Guide](docs/NRA_DEVELOPER_GUIDE_RU.md)** — Для контрибьюторов: CDC, Solid-блоки, FUSE mount.
- 🤗 **[HuggingFace: Food-101 Card](docs/HF_README_FOOD101.md)** — Dataset card для Food-101 NRA бенчмарка.
- 🤗 **[HuggingFace: CIFAR-10 Card](docs/HF_README_CIFAR10.md)** — Dataset card для CIFAR-10 NRA демо.

## Лицензия
Ядро `nra-core`, `nra-cli` и `nra-python` распространяются под лицензией **MIT**.
