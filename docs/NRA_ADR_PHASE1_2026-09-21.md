# ADR Phase 1 — Canonical unpublished 2.7.0

- Status: Accepted
- Date: 2026-09-21
- Scope: решения и implementation spec. Production-код в этом документе не пишется и не применяется.
- Canon: [`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md) Phase 1, [`NRA_ADR_PHASE0_2026-09-21.md`](nra/docs/NRA_ADR_PHASE0_2026-09-21.md)
- Worktree: `nra/`. Не пушить, не тегировать, не публиковать.

Push, PyPI, GitHub Release, Hugging Face sync и revoke токена — **gated steps** внизу, не работа этой фазы.

## Context

| Факт | Evidence |
| --- | --- |
| Product SemVer исходников всё ещё `2.6.0`, хотя Phase 0 breaks лежат в Unreleased | [`workspace.package.version`](nra/Cargo.toml:14), [`__version__`](nra/nra-python/nra_datasets/__init__.py:14), [`## [Unreleased]`](nra/CHANGELOG.md:3) |
| Git-тег `v2.6.0` = снимок `63cb53a` от 2026-06-18, не это дерево | [`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md:6) |
| PyPI опубликованной линейки — v1.0.2; локальный 2.6.0 не опубликован | [`README.md`](nra/README.md:8), [`CHANGELOG.md`](nra/CHANGELOG.md:19) |
| Header не является product SemVer: `FORMAT_VERSION = 3`, `HEADER_SIZE = 32` | [`format.rs`](nra/nra-core/src/format.rs:2) |
| Manifest magic — третья ось: `NRA\x01`…`NRA\x06` и `{` | [`manifest.rs`](nra/nra-core/src/manifest.rs:171), [`MANIFEST_MAGIC_V5`](nra/nra-core/src/manifest.rs:588), [`MANIFEST_MAGIC_V6`](nra/nra-core/src/varint_manifest.rs:11) |
| Канонический HTTP-путь уже собран, legacy-ридер жив | [`CloudArchive`](nra/nra-python/src/lib.rs:429) → [`HttpRandomAccess`](nra/nra-registry/src/http_stream.rs:18) + [`AsyncBetaReader`](nra/nra-core/src/async_reader.rs:44); [`HttpReader`](nra/nra-registry/src/http_reader.rs:6) |
| CI Phase 0 уже mandatory; publish/release — нет | [`ci.yml`](nra/.github/workflows/ci.yml:35), [`publish.yml`](nra/.github/workflows/publish.yml:95), [`release.yml`](nra/.github/workflows/release.yml:3) |
| Python extras Phase 0 уже сделаны | [`pyproject.toml`](nra/nra-python/pyproject.toml:22) |

Phase 0 breaks, которые запрещают оставить строку версии `2.6.0`: AAD у [`encrypt_block`](nra/nra-core/src/crypto.rs), strict [`read_file`](nra/nra-core/src/beta_reader.rs), BLOCK encrypted [`delta_pack`](nra/nra-core/src/delta.rs), SHM opt-in, lazy `nra_datasets`. Header при этом не менялся.

---

## Decision 1 — Product SemVer: source **2.7.0**, тег не трогать

**Choice:** поднять строку версии исходников до `2.7.0`. Тег `v2.6.0` не переносить и новый тег не создавать.

Тег указывает на `63cb53a` без Phase 0 breaks; та же строка `2.6.0` в текущем дереве уже описывает другой контракт. `2.6.1` нельзя: ломаются сигнатуры crypto, поведение `read_file` / `delta_pack` / `NRA_SHM_CACHE` и импорт `nra_datasets` — это не patch. Строгий SemVer звал бы `3.0.0`, но roadmap резервирует `v3.0.0` под двухъярусный layout (non-goal), а [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2) уже равен 3. Неопубликованная линия 2.x поэтому получает minor `2.7.0` с явным Breaking. PyPI v1.0.2 этим bump не обновляется.

Контракт строк (один bump, без тега):

| Место | Было | Станет |
| --- | --- | --- |
| [`workspace.package.version`](nra/Cargo.toml:14) | `2.6.0` | `2.7.0` |
| члены workspace с `version.workspace = true` | наследуют | наследуют, отдельно не писать |
| [`nra_datasets.__version__`](nra/nra-python/nra_datasets/__init__.py:14) | `2.6.0` | `2.7.0` |
| maturin `dynamic = ["version"]` | из Cargo | не трогать [`pyproject.toml`](nra/nra-python/pyproject.toml:19) |
| CHANGELOG | `## [Unreleased]` | перенести Phase 0 notes в `## [2.7.0] - 2026-09-21` + строка «source only, tag not created»; сверху пустой `## [Unreleased]` |
| git tag / PyPI | `v2.6.0` локально, PyPI `1.0.2` | без изменений |

Не менять [`BetaManifest::new`](nra/nra-core/src/manifest.rs:565) строку `"3.0.0-beta"`: это не product SemVer.

---

## Decision 2 — Три оси версий, header не трогать

**Choice:** product SemVer, header `FORMAT_VERSION` и manifest magic независимы. В Phase 1 меняется только первая. `HEADER_SIZE` остаётся 32, `FORMAT_VERSION` остаётся 3.

Публичная таблица — этот ADR и короткий блок в [`README.md`](nra/README.md) / [`README_RU.md`](nra/README_RU.md). CHANGELOG говорит только о product SemVer и не называет magic «версией v6».

| Ось | Где живёт | Сейчас | Phase 1 |
| --- | --- | --- | --- |
| Product SemVer | Cargo / `__version__` / CHANGELOG / будущий тег `vMAJOR.MINOR.PATCH` | source `2.6.0`, tag `v2.6.0`, PyPI `1.0.2` | source `2.7.0`; tag и PyPI не двигать |
| Header | [`MAGIC_BYTES`](nra/nra-core/src/format.rs:1) `NRA\0`, [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2), [`HEADER_SIZE`](nra/nra-core/src/format.rs:3) | version 3, 32 байта | не менять байты, константу и размер |
| Manifest magic | 4 байта сразу после header | см. таблицу ниже | не вводить `NRA\x07`, не переименовывать |

Magic (не SemVer):

| Байты | Роль | Запись сегодня |
| --- | --- | --- |
| `NRA\0` | magic файла, не манифеста | header |
| `NRA\x01` | raw MsgPack | стабилизация / чтение |
| `NRA\x02` | zstd MsgPack | default [`serialize`](nra/nra-core/src/manifest.rs:197) у MsgPack-манифеста |
| `NRA\x03` / `\x04` / `\x05` | flat | чтение; новый flat-default — `\x05` |
| `NRA\x06` | landmarked varint | только [`set_varint_manifest(true)`](nra/nra-core/src/beta_writer.rs:63); pure-Python читает лишь это |
| `{` | legacy JSON | чтение старого `Manifest`; единственный parse у [`HttpReader`](nra/nra-registry/src/http_reader.rs:50) |

`crypto_version` и флаг `0x200` — поля summary/flat, не версия header. v3 layout / 8 KB bloom — non-goal, как в Phase 0.

---

## Decision 3 — Один канонический HTTP reader

**Choice:** канон — [`HttpRandomAccess`](nra/nra-registry/src/http_stream.rs:18) + [`AsyncBetaReader`](nra/nra-core/src/async_reader.rs:44) + Python [`CloudArchive`](nra/nra-python/src/lib.rs:429). [`HttpReader`](nra/nra-registry/src/http_reader.rs:6) deprecate, не удалять.

[`HttpReader::open`](nra/nra-registry/src/http_reader.rs:16) блокирующий, парсит только JSON [`Manifest`](nra/nra-registry/src/http_reader.rs:50) и держит cap 1 GiB ([`http_reader.rs`](nra/nra-registry/src/http_reader.rs:35)), то есть не читает flat/varint и не несёт лимиты Phase 0. CLI [`stream_beta`](nra/nra-cli/src/main.rs:466) уже на каноне. Единственный in-tree вызов legacy — [`cloud_stream.rs`](nra/nra-registry/examples/cloud_stream.rs:2).

Контракт кода (делает code role, не этот ADR):

- `#[deprecated(since = "2.7.0", note = "use HttpRandomAccess + AsyncBetaReader")]` на тип и методы [`HttpReader`](nra/nra-registry/src/http_reader.rs:6).
- [`pub use`](nra/nra-registry/src/lib.rs:2) оставить: внешние крейты не ломать. На реэкспорте `#[allow(deprecated)]`, иначе [`cargo clippy … -D warnings`](nra/.github/workflows/ci.yml:39) покраснеет.
- Пример не переписывать на async. На [`cloud_stream.rs`](nra/nra-registry/examples/cloud_stream.rs) — `#[allow(deprecated)]` и комментарий «legacy JSON demo». Файл не удалять.
- Не ослаблять cap и не «чинить» JSON-ридер лимитами Phase 0: это другой протокол, не канон.
- README: одна строка, что cloud path = `CloudArchive`, не `HttpReader`.

---

## Decision 4 — Upload невозможен при красном CI

**Choice:** не расширять матрицу. [`publish.yml`](nra/.github/workflows/publish.yml), [`release.yml`](nra/.github/workflows/release.yml) и [`sync_hf.yml`](nra/.github/workflows/sync_hf.yml) вызывают существующий [`ci.yml`](nra/.github/workflows/ci.yml) через `workflow_call`. Шаг upload исполняется только если gate зелёный и `vars.NRA_PUBLISH == 'true'`. Переменную не задавать — реального upload нет.

Сейчас tag `v*` собирает колёса и вызывает maturin upload, не ожидая [`rust_ci`](nra/.github/workflows/ci.yml:13) / [`python_wheel`](nra/.github/workflows/ci.yml:47). [`release.yml`](nra/.github/workflows/release.yml) на `v*.*.*` сразу кладёт бинарники в GitHub Release. `needs:` между файлами само не заработает: CI на теги не подписан.

Spec (devops, YAML only):

1. В [`ci.yml`](nra/.github/workflows/ci.yml) добавить только `workflow_call:`. Jobs, runner `ubuntu-latest`, Python `3.10`, команды fmt/clippy/test/pytest не менять. `continue-on-error` не возвращать. Теги в `on.push` этого файла не добавлять (иначе двойной прогон).
2. В caller-ах первый job `ci:` с `uses: ./.github/workflows/ci.yml`. Списки OS/arch **не менять** и не ставить build-job `needs: ci` (сборки параллельны CI; запрещён upload). Разрез [`release.yml`](nra/.github/workflows/release.yml) на `build` + `publish` — не новая платформа.
3. Upload вынести в отдельный job, если он сейчас внутри матрицы. Свой `if` **заменяет** неявный `success()`: каждый `needs` проверяется явно. `always()` нужен, чтобы предикат посчитался после красного соседа; `failure` / `cancelled` / `skipped` не проходят.

[`publish.yml`](nra/.github/workflows/publish.yml) job `release` (матрицу не менять):

```yaml
needs: [ci, linux, windows, macos, sdist]
if: >-
  always()
  && needs.ci.result == 'success'
  && needs.linux.result == 'success'
  && needs.windows.result == 'success'
  && needs.macos.result == 'success'
  && needs.sdist.result == 'success'
  && vars.NRA_PUBLISH == 'true'
  && startsWith(github.ref, 'refs/tags/')
```

[`release.yml`](nra/.github/workflows/release.yml): `softprops/action-gh-release` сейчас шаг внутри matrix-job `build` — этот job не может `needs: build` сам на себя, а соседняя OS успеет выложить asset до падения другой. `build` только компилирует и кладёт бинарник в `actions/upload-artifact` (без `needs: ci` и без своего `if`). Новый job `publish` (не новая OS):

```yaml
needs: [ci, build]
if: >-
  always()
  && needs.ci.result == 'success'
  && needs.build.result == 'success'
  && vars.NRA_PUBLISH == 'true'
  && startsWith(github.ref, 'refs/tags/')
```

[`sync_hf.yml`](nra/.github/workflows/sync_hf.yml) job `sync`:

```yaml
needs: [ci]
if: >-
  needs.ci.result == 'success'
  && vars.NRA_PUBLISH == 'true'
  && startsWith(github.ref, 'refs/tags/')
```

4. `vars.NRA_PUBLISH` не создавать. Секреты `PYPI_API_TOKEN` / `HF_TOKEN` не читать и не печатать. `workflow_dispatch` на эти три файла не добавлять.
5. Будущий тег, если когда-нибудь разрешат publish, только `v2.7.0` (форма `vMAJOR.MINOR.PATCH` = Cargo). `v2.7` совпал бы с [`publish.yml`](nra/.github/workflows/publish.yml:6) `v*` и не совпал бы с [`release.yml`](nra/.github/workflows/release.yml:6) `v*.*.*`. Сейчас тег не ставить.
6. Проверка — статическая: у upload-job есть `needs` на reusable CI и на каждый build-job, `if` требует `success` по каждому и `NRA_PUBLISH`; матрица platform не выросла. `gh workflow run` / push не делать.

`permissions: contents: write` оставить только у job, который когда-нибудь выложит GitHub Release. Gate — `contents: read`.

---

## Decision 5 — Docs hygiene

**Choice:** править только канон релиза. Дубликаты схлопнуть в указатель. Исторические отчёты не переписывать. `file://` убрать только в канон-наборе.

Канон (techwriter):

| Файл | Что сделать |
| --- | --- |
| [`README.md`](nra/README.md), [`README_RU.md`](nra/README_RU.md) | source `2.7.0` unpublished; PyPI badge остаётся `1.0.2`; таблица трёх осей; roadmap row `2.7.0` вместо «v2.6.0 Trust»; install-команды = Decision 6, не `pip install nra` как способ получить 2.7.0; whitepaper/HF пометить historical |
| [`nra-python/README.md`](nra/nra-python/README.md) | status notice оставить и поправить на 2.7.0; убрать подачу v4.5/«Legacy Formats Are Dead»/radar как текущий контракт. Числа не выдумывать. Extras не описывать заново — они уже есть |
| [`CHANGELOG.md`](nra/CHANGELOG.md) | заголовок версии делает code role; techwriter меняет [`file://` на ai_rules](nra/CHANGELOG.md:153) на repo-relative [`ai_rules.md`](nra/ai_rules.md) |
| [`docs/walkthrough.md`](nra/docs/walkthrough.md) | v6.0–v6.6 и прочие `file://` → relative от `nra/docs/`; сверху баннер «historical, не контракт 2.7.0». Цифры бенчмарков не трогать |
| [`SECURITY.md`](nra/SECURITY.md) | supported: source 2.7.0 (fixes, не релиз); tag `v2.6.0` и PyPI 1.0.x эти fixes не содержат. Email-заглушку не выдумывать |
| [`CONTRIBUTING.md`](nra/CONTRIBUTING.md) | команды как [`ci.yml`](nra/.github/workflows/ci.yml:39); убрать `nra-gui` / несуществующий `nra-spec` из обязательного дерева; Rust «stable, edition 2024», не badge `1.80+`; Python tested 3.10 |

Дубликаты — заменить телом-указателем на [`README.md`](nra/README.md) / [`README_RU.md`](nra/README_RU.md) (не git-purge): [`README 2.md`](nra/README%202.md), [`README_RU 2.md`](nra/README_RU%202.md), [`README_v2_draft.md`](nra/README_v2_draft.md).

Historical, тело не переписывать. [`HF_README_CIFAR10.md`](nra/docs/HF_README_CIFAR10.md), [`HF_README_FOOD101.md`](nra/docs/HF_README_FOOD101.md), [`HF_README_NRA_BENCHMARKS.md`](nra/docs/HF_README_NRA_BENCHMARKS.md) — только баннер «не product contract»; sync на Hub не запускать. Не трогать: [`ai_rules.md`](nra/ai_rules.md), [`ПЛАН_v2x.md`](nra/docs/ПЛАН_v2x.md), combined/whitepaper/future docs — их `file://` остаются долгом вне Phase 1.

---

## Decision 6 — Supported matrix = текущие workflow

**Choice:** поддержать ровно то, что уже гоняет CI. Джобы, OS, Python и архитектуры не добавлять. `requires-python >=3.8` не сужать и не считать протестированным.

| Workflow | Когда | Runner / arch | Python | Что доказывает |
| --- | --- | --- | --- | --- |
| [`ci.yml`](nra/.github/workflows/ci.yml) | push `main`/`dev`, PR `main` | `ubuntu-latest` | 3.10 | fmt, clippy `-D warnings`, `cargo test --workspace --exclude nra-python --all-targets`, wheel smoke, `pytest -q nra-python/tests` |
| [`build_test.yml`](nra/.github/workflows/build_test.yml) | push `dev`, dispatch | linux x86_64, linux aarch64 (`ubuntu-22.04`), windows x64, macos universal2 (`macos-14`) | 3.10 | сборка колеса; aarch64 только artifact. Не publish-gate |
| [`publish.yml`](nra/.github/workflows/publish.yml) | tag `v*` | те же четыре + sdist | 3.10 | будущие колёса; не доказательство тестов |
| [`release.yml`](nra/.github/workflows/release.yml) | tag `v*.*.*` | ubuntu + windows | — | CLI-бинарники; macOS CLI job нет и не добавлять |

Rust: файл `rust-toolchain` и ключ `rust-version` отсутствуют. CI ставит `dtolnay/rust-toolchain@stable`. Workspace [`edition = "2024"`](nra/Cargo.toml:15). Badge `1.80+` устарел (edition 2024 не собирается как 1.80) — в доках писать «Rust stable (edition 2024)», pin MSRV не вводить. FUSE/eBPF/CUDA в default features выключены — в supported не входят. [`ci.yml`](nra/.github/workflows/ci.yml) ставит `libfuse-dev`, но clippy/test идут без `--all-features`.

Команды чистого checkout (их и писать в README / CONTRIBUTING):

```bash
cargo fmt --all -- --check
cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings
cargo test --workspace --exclude nra-python --all-targets
python3 -m pip install maturin pytest
maturin build --release -m nra-python/Cargo.toml -i python3.10
python3 -m pip install nra-python/dist/*.whl   # локальное колесо, не PyPI
python3 -c "import nra"
python3 -m compileall nra-python
python3 -m pytest -q nra-python/tests
```

`pip install nra` с PyPI по-прежнему даёт 1.0.2, не 2.7.0.

---

## Non-goals

- Phase 2 benchmarks и правка чисел в whitepaper/walkthrough/HF cards
- v3 layout, смена [`HEADER_SIZE`](nra/nra-core/src/format.rs:3) / [`FORMAT_VERSION`](nra/nra-core/src/format.rs:2), новый manifest magic
- GPU / FUSE / eBPF как продукт, расширение CI `--all-features`
- повтор Python extras
- Obsidian write, git history purge, перенос тега `v2.6.0`
- фактический git push, PyPI upload, GitHub Release, HF sync, установка `NRA_PUBLISH`

---

## Roadmap item → files → DoD

| Roadmap Phase 1 | Decision | Files | DoD |
| --- | --- | --- | --- |
| Decide whether local v2.6.0 is canonical | D1 | [`Cargo.toml`](nra/Cargo.toml), [`__init__.py`](nra/nra-python/nra_datasets/__init__.py), [`CHANGELOG.md`](nra/CHANGELOG.md) | source `2.7.0`; тег `v2.6.0` на `63cb53a`; нового тега нет |
| Synchronize GitHub, Cargo, Python, README, CHANGELOG, PyPI | D1, D4, D5 | те же + README EN/RU + workflows | исходники и канон-доки совпадают; PyPI/GitHub не синхронизированы физически (gated) |
| Separate product / header / manifest versions | D2 | README EN/RU; [`format.rs`](nra/nra-core/src/format.rs) без diff | три оси в README; header 32 / version 3 |
| Keep one canonical HTTP reader | D3 | [`http_reader.rs`](nra/nra-registry/src/http_reader.rs), [`lib.rs`](nra/nra-registry/src/lib.rs), [`cloud_stream.rs`](nra/nra-registry/examples/cloud_stream.rs) | deprecated + allow; файл и `pub use` на месте; пример собирается |
| Fix Python extras | — | [`pyproject.toml`](nra/nra-python/pyproject.toml) | diff нет, Phase 0 закрыл |
| Supported Rust/Python/OS matrix | D6 | README EN/RU, [`CONTRIBUTING.md`](nra/CONTRIBUTING.md), [`SECURITY.md`](nra/SECURITY.md) | матрица = таблица D6; новых runner-ов нет |
| fmt, clippy, pytest mandatory | уже Phase 0 | [`ci.yml`](nra/.github/workflows/ci.yml) | gates не ослаблены; добавлен только `workflow_call` |
| Remove `file://` and stale v6 claims | D5 | канон-набор D5 | в канон-наборе нет `file://` и нет v6 как текущего релиза; historical файлы не вычищены |
| Exit: clean checkout installs from documented commands | D6 | README, CONTRIBUTING | команды D6; не обещают PyPI 2.7.0 |
| Exit: release cannot publish with failing checks | D4 | [`publish.yml`](nra/.github/workflows/publish.yml), [`release.yml`](nra/.github/workflows/release.yml), [`sync_hf.yml`](nra/.github/workflows/sync_hf.yml) | upload-job требует `success` у CI и у каждого build-job плюс `NRA_PUBLISH`; переменная не задана; матрица OS прежняя |

---

## Gated steps

Не выполнять в Phase 1. Даже после зелёного YAML:

1. `git push` любой ветки и любого тега.
2. Создание или перенос тегов `v2.6.0` / `v2.7.0`.
3. Установка repository variable `NRA_PUBLISH`.
4. `maturin upload`, PyPI, использование `PYPI_API_TOKEN`.
5. Публикация GitHub Release assets ([`release.yml`](nra/.github/workflows/release.yml)).
6. Hugging Face README sync ([`sync_hf.yml`](nra/.github/workflows/sync_hf.yml)) и любое чтение `HF_TOKEN`.
7. Revoke токена и purge git history (хвост Phase 0, не этот ADR).
8. Запись в Obsidian.

---

## Brief — code

Не пушить. Header не менять. `HttpReader` не удалять. Extras не трогать. Workflow не редактировать.

1. [`Cargo.toml`](nra/Cargo.toml:14) `version = "2.7.0"`.
2. [`__init__.py`](nra/nra-python/nra_datasets/__init__.py:14) `__version__ = "2.7.0"`.
3. [`CHANGELOG.md`](nra/CHANGELOG.md:3): переименовать текущий Unreleased в `## [2.7.0] - 2026-09-21`, первая строка секции — source version, tag not created, PyPI still 1.0.2. Новый пустой `## [Unreleased]` сверху. Ссылку `file://` не чинить (это techwriter).
4. Deprecate [`HttpReader`](nra/nra-registry/src/http_reader.rs:6) как в D3; [`lib.rs`](nra/nra-registry/src/lib.rs:2) `allow(deprecated)` на реэкспорте; [`cloud_stream.rs`](nra/nra-registry/examples/cloud_stream.rs) `allow(deprecated)` без смены стека.
5. Проверки — команды D6. Не `--all-features`. Не `maturin upload`.

## Brief — devops

Только YAML D4. Матрицу не расширять. Секреты не трогать. Workflow не запускать. `NRA_PUBLISH` не задавать. После правки — статический просмотр `if`/`needs`, не `gh workflow run`.

Файлы: [`ci.yml`](nra/.github/workflows/ci.yml), [`publish.yml`](nra/.github/workflows/publish.yml), [`release.yml`](nra/.github/workflows/release.yml), [`sync_hf.yml`](nra/.github/workflows/sync_hf.yml). [`build_test.yml`](nra/.github/workflows/build_test.yml) не менять.

## Brief — techwriter

Только набор D5. Не выдумывать бенчмарки и не переписывать historical combined/whitepaper/`ai_rules.md`/`ПЛАН_v2x.md`. Не запускать HF sync.

В README EN/RU: три оси (D2), матрица и команды (D6), строка что канонический cloud reader — `CloudArchive` (`HttpRandomAccess` + `AsyncBetaReader`), а `HttpReader` deprecated. Badge PyPI `1.0.2` оставить. Rust badge заменить на stable/edition 2024, без нового MSRV.
