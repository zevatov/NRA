# NRA DDP fix evidence: P1-16/F071

- **Дата:** 2026-10-01.
- **Скоуп:** исправление `NRADistributedSampler` для `world_size > num_samples` и связанных семантик shard/padding; F071/P1-16. Параллельный аудит не закрывается этим документом.
- **Базовая ревизия:** `63cb53a657957ece60b2c4a37c2bf136cf566850`.
- **Рабочее дерево:** до пакета было 104 записи `git status --porcelain`; на финальной проверке — 107. Предыдущие dirty changes не сбрасывались, не stash/reset/clean/revert/commit/push не выполнялись.
- **Ограничение среды:** macOS aarch64; Python 3.14.7 системный не использовался для сборки из-за ограничения PyO3 0.22; использовано отдельное ранее существовавшее окружение `.audit-sandbox/nra/nra-python/.venv-audit` с Python 3.13.7.

## 1. Objective, baseline и контракт

**Objective:** убрать подтверждённый `ZeroDivisionError` на рангах без локального шарда и сохранить ожидаемую distributed sampler semantics: детерминированный порядок по `seed + epoch`, корректный `shuffle`, глобальные `drop_last`/padding, одинаковое число samples на rank, безопасные пустые входы и явная валидация аргументов.

**Baseline-дефект:** исходный Python-код сначала получал локальный stride-шард, затем вычислял `padding_needed / len(indices)`. При датасете из 1 элемента и `num_replicas=4` rank 0 возвращал `[0]`, ранги 1–3 падали с `ZeroDivisionError`.

**Принятая семантика:** сначала строится единый глобальный epoch order; при `drop_last=False` он циклически дополняется его префиксом до `ceil(N / world_size) * world_size`; при `drop_last=True` глобальный хвост обрезается до `floor(N / world_size) * world_size`; затем берётся `order[rank::world_size]`. Для `N=0` padding не создаётся и все shards пусты. Поэтому padding может повторять sample между rank — это целевая семантика DistributedSampler, а не гарантия непересечения при padding.

**Оценка сложности:** для одного вызова Python sampler в худшем, среднем и лучшем случаях время `O(N + P)`, память `O(N + P)`, где `N` — размер датасета, `P` — padded global order; для `drop_last=True`, если `N` делится на `world_size`, `P=N`, а для пустого датасета фактически `O(1)` дополнительной работы сверх пустых списков. Это заявленные асимптотические свойства, не измеренный benchmark.

**Техническая оговорка:** native Rust `DeterministicSampler::shard()` остаётся непаддированным stride API. Python `NRADistributedSampler` намеренно использует native `permutation()` и выполняет distributed padding в Python, поэтому его семантика не зависит от длины локального native shard.

## 2. Реально изменённые файлы

- [`nra/nra-python/nra_datasets/pytorch_ddp.py`](../nra-python/nra_datasets/pytorch_ddp.py) — проверка `world_size > 0` и `0 <= rank < world_size`; глобальные pad/truncate и последующий rank stride; `RuntimeError` вместо внутреннего assert при невозможной длине.
- [`nra/nra-python/nra_datasets/pure_python_reader.py`](../nra-python/nra_datasets/pure_python_reader.py) — fallback получил `permutation()` и такую же валидацию shard-аргументов; это необходимо, чтобы fallback не возвращал иную ошибочную семантику.
- [`nra/nra-python/src/lib.rs`](../nra-python/src/lib.rs) — FFI-методы `shard`/`shard_block_window` возвращают `PyResult` и преобразуют `world_size=0`, invalid rank и invalid block parameters в `ValueError`, не допуская Rust `step_by(0)` panic через Python API.
- [`nra/nra-core/src/sampler.rs`](../nra-core/src/sampler.rs) — `shard`, `shard_block_window` и `remaining_indices` возвращают `Result`; введён `SamplerError` для world/rank/block validation, поэтому invalid direct Rust calls не доходят до `step_by(0)`. Все текущие Rust callsites обновлены.
- [`nra/nra-python/tests/test_ddp_sampler.py`](../nra-python/tests/test_ddp_sampler.py) — edge/regression tests: `N=0`, `N<world_size`, неделимый `N`, `drop_last`, shuffle/seed/epoch oracle, invalid Python args, native FFI validation, fallback validation и детерминизм.

## 3. Regression и тестовое покрытие

Добавлены проверки:

- исходный симптом `N=1`, `world_size=4`: все ранги дают валидный `[0]`, падения нет;
- `N=0` при обоих значениях `drop_last`: все rank дают `[]`;
- `N=3`, `world_size=5`: глобальный порядок `[0,1,2,0,1]` распределяется как `[[0],[1],[2],[0],[1]]`;
- `drop_last=True`: хвост отбрасывается глобально до делимого размера;
- параметризованные размеры, seed/epoch, shuffle/no-shuffle и drop_last сравниваются с независимым глобальным oracle;
- `world_size=0`, отрицательный/вне диапазона rank дают `ValueError`;
- native `nra.DeterministicSampler` проверяет invalid shard args, invalid block-window args, valid empty shards и unpadded native stride;
- pure-Python fallback проверяет padding, invalid shard args и invalid block-window args.

## 4. Выполненные проверки и exit codes

Команды запускались через локальный memo shell.

| Проверка | Команда/среда | Exit | Фактический результат |
|---|---|---:|---|
| Red regression против исходного класса | Python 3.13.7; класс загружен из `git show HEAD:nra-python/nra_datasets/pytorch_ddp.py` в память | 1 | `19 failed, 48 passed, 27 deselected`; failures включают исходный `ZeroDivisionError` на пустом локальном шарде и неверный padding |
| Maturin build/install | `VIRTUAL_ENV=/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit PYO3_PYTHON=/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python /Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python -m maturin develop --manifest-path nra-python/Cargo.toml` | 0 | Rust extension пересобрана и установлена как `nra-2.7.0` |
| Targeted Python regression | `VIRTUAL_ENV="/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit" PYTHONPATH="$PWD/nra-python" /Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python -m pytest nra-python/tests/test_ddp_sampler.py -q` | 0 | `96 passed` |
| Full existing Python suite | `VIRTUAL_ENV="/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit" PYTHONPATH="$PWD/nra-python" /Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python -m pytest nra-python/tests -q` | 0 | `170 passed, 1 warning`; warning — существующий PyTorch read-only buffer в `nra_datasets/pytorch.py:1244`, не связан с F071 |
| Rust format | `cargo fmt --all --check` | 0 | формат затронутых Rust-файлов подтверждён |
| Rust sampler unit tests | `cargo test -p nra-core sampler::tests --lib` | 0 | `14 passed, 0 failed` |
| Rust workspace tests | `cargo test --workspace --exclude nra-python` | 0 | все suites завершились без failure; в core `115 passed` |
| Python binding type/build check | `VIRTUAL_ENV="/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit" PYO3_PYTHON="/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python" cargo check -p nra-python` | 0 | check завершён успешно |
| Python binding clippy | `VIRTUAL_ENV="/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit" PYO3_PYTHON="/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python" cargo clippy -p nra-python --all-targets` | 0 | 63 warnings в `nra-python/src/lib.rs`, ошибок нет; warnings не исправлялись как unrelated cleanup |
| Python lint availability | `/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python -m ruff check nra-python/nra_datasets/pytorch_ddp.py nra-python/tests/test_ddp_sampler.py`; `/Users/stanislav/Проекты/NRA/.audit-sandbox/nra/nra-python/.venv-audit/bin/python -m flake8 nra-python/nra_datasets/pytorch_ddp.py nra-python/tests/test_ddp_sampler.py` | not run | оба инструмента отсутствуют в venv: `No module named ruff/flake8`; Python lint не выполнен |
| Diff whitespace | `git diff --check` по 5 затронутым файлам | 0 | whitespace-ошибок нет |
| Import provenance | Python 3.13: `nra`, `nra_datasets`, `pytorch_ddp` origin | 0 | extension из `.venv-audit/site-packages`, Python sampler из текущего `nra/nra-python` |

Измеренных throughput/latency/RSS benchmark для sampler не выполнялось; численные улучшения производительности не заявляются.

## 5. Остаточные риски и не проверено

- Core Rust API теперь возвращает `Result` для `DeterministicSampler::shard`, `shard_block_window` и `DataLoaderCheckpoint::remaining_indices`; Python FFI переводит `SamplerError` в `ValueError`. Invalid direct Rust calls больше не доходят до `step_by(0)`.
- `window_size=0`/`files_per_block=0` явно отвергаются Python FFI и pure-Python fallback `shard_block_window`; core `permutation_with_mode` остаётся низкоуровневым permissive helper и для таких параметров не менялся.
- Workspace Rust tests были дополнительно выполнены после API-изменения: `cargo test --workspace --exclude nra-python` завершился exit 0; полный workspace clippy с `-D warnings`, Windows target и Python 3.14 build не запускались. Python 3.14 build известен как несовместимый с текущим PyO3 0.22.6 по baseline evidence.
- Полный Python suite прошёл с одним ранее существовавшим предупреждением; warning не скрывался и не маскировался. Последний финальный прогон: `170 passed, 1 warning`, exit 0.
- Dirty changes предыдущих пакетов оставлены на месте; этот документ не утверждает чистоту дерева и не является завершением аудита.
