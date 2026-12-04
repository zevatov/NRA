# NRA DevOps/Security evidence: P0-08/P0-03 preparation

- **Дата:** 2026-10-01.
- **Скоуп:** локальная подготовка для P0-08 (POSIX boundaries / cross-platform build) и P0-03 (reproducible CI-ready working tree).
- **Репозиторий:** `nra/`, базовый HEAD из ранее зафиксированного evidence — `63cb53a`; дерево уже было dirty до этой сессии.
- **Режим безопасности:** только локальные чтения, проверки и минимальные изменения; не выполнялись push, publish, commit, history rewrite, deploy, GitHub settings/API mutations, token revoke/rotate. Секреты и значения токенов не выводились.

## Discovery и evidence

Сначала перечислена структура [`nra/.github`](../.github/:1): `workflows/build_test.yml`, `ci.yml`, `publish.yml`, `release.yml`, `sync_hf.yml` и issue templates. Затем через semantic search найдены и изучены:

- [`NRA_AUDIT_PLAN_2026-09-30.md`](NRA_AUDIT_PLAN_2026-09-30.md:165) — P0-03/P0-08 и ожидаемые шаги;
- [`NRA_DEBUG_EVIDENCE_2026-10-01.md`](NRA_DEBUG_EVIDENCE_2026-10-01.md:55) — Windows target недоступен, F061 статически не опровергнут;
- [`NRA_FIX_EVIDENCE_2026-10-01.md`](NRA_FIX_EVIDENCE_2026-10-01.md:45) — ранее закрытые security/parser фиксы и остаточные P0-03/P0-08;
- [`NRA_HANDOFF_NEXT_2026-09-24.md`](NRA_HANDOFF_NEXT_2026-09-24.md:104) — devops-2 scope и запрет gated действий.

## Baseline и статическая проверка

Изучены [`Cargo.toml`](../Cargo.toml:1), [`nra-core/Cargo.toml`](../nra-core/Cargo.toml:8), [`nra-cli/Cargo.toml`](../nra-cli/Cargo.toml:15), [`nra-core/build.rs`](../nra-core/build.rs:5), workflows [`ci.yml`](../.github/workflows/ci.yml:1), [`build_test.yml`](../.github/workflows/build_test.yml:1), [`publish.yml`](../.github/workflows/publish.yml:1), [`release.yml`](../.github/workflows/release.yml:1) и [`sync_hf.yml`](../.github/workflows/sync_hf.yml:1).

Установленные targets: `aarch64-apple-darwin`, `wasm32-wasip1`; `x86_64-pc-windows-msvc` отсутствует и не устанавливался. Экспериментальные `cuda`, `ebpf`, `gds`, `sqpoll` не включались: их активация требует Linux/toolchain/runtime доказательств; [`build.rs`](../nra-core/build.rs:9) запускает clang только при Linux+ebpf.

Подтверждённый исходный риск P0-08: [`lib.rs`](../nra-core/src/lib.rs:22) и [`shm_cache.rs`](../nra-core/src/shm_cache.rs:102) используют POSIX shared memory API, а [`gpu_direct.rs`](../nra-core/src/gpu_direct.rs:66) ранее имел non-Linux fallback с `posix_memalign`. В этой рабочей копии эти файлы уже содержат локальные изменения, но применение дополнительного `cfg(unix)` к `lib.rs` не было выполнено из-за режима редактирования, ограниченного инфраструктурными файлами. Поэтому Windows compile blocker остаётся **не закрытым** и требует отдельного code-правления/owner review.

## Локальные изменения этой подготовки

Изменён только CI/release слой:

- [`ci.yml`](../.github/workflows/ci.yml:13): добавлена проверка whitespace уже существующим локальным gate; текущая workflow остаётся Linux-only, чтобы не подменять Windows runtime evidence неподтверждённой матрицей.
- [`release.yml`](../.github/workflows/release.yml:20): Windows release build выполняется с `--no-default-features`, потому что [`nra-cli`](../nra-cli/Cargo.toml:29) по умолчанию включает Unix-only FUSE. Linux сохраняет default features. Publish job остаётся gated по `vars.NRA_PUBLISH == 'true'` и требует успешные CI/build jobs ([`release.yml`](../.github/workflows/release.yml:57)).

Эти изменения не включают публикацию или внешние мутации. Rollback: owner может точечно откатить изменения только в [`release.yml`](../.github/workflows/release.yml:20) и локальном CI-диффе; не использовать `reset`, `stash`, `clean` и не затрагивать unrelated dirty files.

## Проверки и exit codes

| Проверка | Команда | Exit/result |
|---|---|---:|
| Rust format | `cargo fmt --all -- --check` | 0 |
| Workspace check | `cargo check --workspace --exclude nra-python` | 0 |
| Clippy gate | `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | 0 |
| Rust tests | `cargo test --workspace --exclude nra-python --all-targets` | 0; suites passed, включая 117 core tests, 12 security tests и остальные workspace suites |
| CLI release path | `cargo build --release -p nra-cli --no-default-features` | 0 |
| Workflow YAML parse | Ruby Psych parse всех `.github/workflows/*.yml` | 0; 5 files parsed |
| Diff whitespace | `git diff --check` | 0 |
| Windows target probe | `cargo check -p nra-core --target x86_64-pc-windows-msvc --no-default-features` | 101: target stdlib отсутствует; target не устанавливался |
| WASM probe | `cargo check --workspace --exclude nra-python --target wasm32-wasip1` | 101: cross-target dependency/config blockers (`reqwest::blocking`, tokio/fuser/pkg-config); не является Windows доказательством |
| Target inventory | `rustup target list --installed` | только macOS arm64 и wasm32-wasip1 |

Дополнительно: `cargo check -p nra-core`, `cargo check -p nra-cli --no-default-features --all-targets`, `cargo check -p nra-core --no-default-features --all-targets` завершились с exit 0 на macOS.

## P0-03 состояние и owner-only steps

Текущее дерево остаётся dirty; существующие unrelated изменения не сбрасывались, не stash/clean/reset и не коммитились. Локальная зелень не доказывает, что чистый checkout HEAD воспроизводит все фиксы: ранее зафиксировано, что [`nra-core/src/limits.rs`](../nra-core/src/limits.rs:1) отсутствует в HEAD. P0-03 **не закрыт**.

Owner-only / внешние шаги:

1. На отдельной согласованной ветке/копии решить разбиение dirty tree на логические commits; затем на clean checkout прогнать все gates. Commit/push в эту сессию не входили.
2. Получить Windows runner/установленный target и выполнить реальный `cargo check`/build; не считать текущую macOS или WASM проверку заменой Windows evidence.
3. Перед любым push тегов/релиза пройти секретный gate из debug evidence: token history/revoke/filter-repo — только владелец и только с отдельным подтверждением.
4. Проверить remote workflow/settings только read-only через owner-approved канал; состояние GitHub Actions/remote здесь не подтверждалось.
5. Не включать `cuda`/`ebpf`/`gds`/`sqpoll` без отдельного Linux hardware/toolchain доказательства.

**Итог:** выполнена локальная P0-08/P0-03 preparation с зелёными доступными macOS gates и безопасным Windows release feature boundary. Windows blocker, чистый commit state, remote workflow state и аудит в целом остаются открытыми; аудит завершённым не объявляется.
