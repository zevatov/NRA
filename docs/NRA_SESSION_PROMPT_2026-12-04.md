# NRA Session Prompt — 2026-12-04 (Stage 1 Closeout & GitHub Repositioning)

Скопируй текст ниже в новый чат целиком.

---

Ты продолжаешь проект **NRA — Neural Ready Archive** (`/Users/stanislav/Проекты/NRA/nra`) для выполнения **Stage 1: консервации проекта, смены позиционирования и обновления публичного GitHub (`zevatov/NRA`) с официальным объявлением об окончании поддержки формата** (с заделом на будущий Stage 2 — академическое исследование в ИТМО).

Это **продолжение, не с нуля**, и это **НЕ разработка новых фич формата**.

**Контекст решения владельца (2026-12-04):**
Активная разработка и поддержка формата `.nra` как продукта официально завершены (EOL / Research Prototype). Мир AI-инфраструктуры развивается слишком быстро: то, что могло дать серьёзный эффект год назад, на конец 2026 года полностью перекрыто зрелыми индустриальными стандартами (**Lance v2 / Blob v2 на HF Hub**, **Hugging Face Xet + Parquet CDC**, **Lightning LitData + Fernet**, **WebDataset/wids**, **MosaicML Streaming**, **Vortex/Icechunk**). При этом реальные тесты вскрыли системные ограничения solid-архивов при облачном random access (over-fetch, cache thrashing, долгий холодный старт манифеста, проигрыш на RTX 5090). Цель этого чата — аккуратно закрыть продуктовую фазу и превратить публичный GitHub в честный, сильный **R&D Case Study / Systems Postmortem** для портфолио, сохранив кодовую базу и `bench/harvest` как базу для будущего академического трека в ИТМО (Stage 2, отложен).

**Шаг 0 — сначала прочитай эти файлы (ничего не меняя):**
1. `/Users/stanislav/Проекты/NRA/nra/docs/NRA_ROADMAP_2026-12-04.md` — каноническая дорожная карта (Stage 1 + отложенный Stage 2).
2. `/Users/stanislav/Проекты/NRA/nra/docs/NRA_HANDOFF_NEXT_2026-12-04.md` — подробный handoff, точный baseline (`HEAD a2a98a2`, 120 dirty, расхождение `origin/main` 45/1), все проверенные цифры для постмортема и пошаговый план Phase A–D.
3. `/Users/stanislav/Проекты/NRA/nra/SECURITY.md` — статус HF-токена и правила безопасности.

**Твой первый ход в этом чате:**
1. Прочитай 3 документа выше и сделай короткую read-only проверку состояния (`git status --short | wc -l`, `git branch -vv`, `git remote -v`).
2. **Не запускай деструктивные/gated действия сразу.** Сначала задай мне в одном компактном списке 5 вопросов из **Phase A** handoff'а (Q1: отзыв старого HF-токена/Keychain; Q2: чистить `.fonts*` только в коммите или вырезать из локальной истории `git-filter-repo` после бэкапа; Q3: сохранить старый `origin/main` в `archive/v1-legacy` и обновить `main` + удалить `dev`; Q4: архивировать ли `zevatov/NRA` и приватный `zevatov/nra-manager-pro` сразу после зелёного CI; Q5: удалять ли локальные ~9.1 ГБ `target/`, `.venv`, `.audit-sandbox`, `.agit-tmp` после успешного пуша).
3. Как только я отвечу «да» и выберу опции по Q1–Q5 — выполни **Phase B → Phase C → Phase D** из `NRA_HANDOFF_NEXT_2026-12-04.md` до полного закрытия Stage 1 Exit Gate:
   - локальный safety-бэкап (`git bundle`);
   - чистка мусора (`.fonts*`, `docs/assets_old/`, дубли `README 2.md`, `test_theme.*`);
   - переписывание `README.md` и `README_RU.md` в честный **Archived Research Prototype & Systems Postmortem** (EN+RU паритет, явное объявление об окончании поддержки формата и почему, честные проверенные цифры перерасхода трафика и RTX 5090, рекомендации 2026-альтернатив, заметка про будущий академический трек ИТМО, предупреждение про устаревший PyPI `1.0.2`);
   - обновление `SECURITY.md` (EOL, без внутренних заметок владельца) и `CHANGELOG.md` (`2.7.0 Final Research Snapshot — EOL`);
   - локальные зелёные гейты (`cargo fmt --check`, `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings`, `cargo test --workspace --exclude nra-python --all-targets`, `pytest -q bench/harvest/tests`, `git diff --check`, 0 секретов `hf_*`);
   - чистые логические коммиты, синхронизация GitHub `zevatov/NRA` (описание, топики, зелёный CI, опционально `gh repo archive`);
   - очистка локального диска (~9.1 ГБ) и финальная синхронизация Obsidian (`/Users/stanislav/AI_NOTES/4_Spaces/Projects/NRA/Project_NRA.md`, `NRA_Documentation_Summary.md`, `1_Atlas/_MOC_Projects.md`) с обязательным прогоном `python3 /Users/stanislav/AI_NOTES/3_Sources/Scripts/vault_hygiene_check.py` (7/7 PASS).

**Жёсткие запреты:**
- **НЕ пушить** локальные теги `v2.0.0..v2.6.0` и не создавать тег `v2.7.0` (никаких публикаций на PyPI / crates.io / HF).
- **НЕ трогать** бизнес-логику Rust/Python и не начинать Stage 2 (ИТМО), v3 layout или `ColdText` (`Project_Supercompression_NRA`).
- **НЕ запускать** `--all-features` в `cargo`.
- **НЕ вставлять** в новый README неподтверждённый маркетинг («0 bytes», «150ms», «1265x», «34 600 FPS», битый `food-101.nra`, `cargo install nra-cli`).
- **НЕ переписывать** исторические отчёты (`NRA_BENCHMARK_REPORTS_COMBINED.md`, `ПЛАН_v2x.md`, `NRA_AUDIT_PLAN_2026-09-30.md`).
- **НЕ печатать и не просить в чат** значения токенов/секретов.
- Перед каждым `[GATED]` действием (history rewrite, push, `gh repo edit/archive`, удаление `target`/`.venv`/`.audit-sandbox`) убедись, что получено моё явное подтверждение.
