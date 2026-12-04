# ADR Phase 0 — Security and correctness contracts

- Status: Accepted
- Date: 2026-09-21
- Scope: Phase 0 only. No production code in this document.
- Canon: [`NRA_HANDOFF_NEXT_2026-09-21.md`](nra/docs/NRA_HANDOFF_NEXT_2026-09-21.md), [`NRA_ROADMAP_2026-09-21.md`](nra/docs/NRA_ROADMAP_2026-09-21.md)
- Constraint: no new experimental subsystems; reuse [`aes-gcm`](nra/nra-core/Cargo.toml:41) and existing archive UUID.

Token revoke/git-history purge is **out of this ADR** — отдельный hygiene-шаг.

## Context

Current core is not a trustworthy random-access archive:

| Defect | Evidence |
| --- | --- |
| Process-local AES-GCM nonce, empty AAD | [`NONCE_COUNTER`](nra/nra-core/src/crypto.rs:20), [`encrypt_block()`](nra/nra-core/src/crypto.rs:30), [`decrypt_block_inplace()`](nra/nra-core/src/crypto.rs:99) |
| Silent holographic/zero fallback on ordinary read | [`BetaReader::read_file()`](nra/nra-core/src/beta_reader.rs:517) → [`get_holographic_fallback()`](nra/nra-core/src/self_healing.rs:55) → zeros [`vec![0u8; size]`](nra/nra-core/src/self_healing.rs:88) |
| Encrypted delta append writes plaintext | [`delta_pack_with_block_size()`](nra/nra-core/src/delta.rs:52) compresses only; still sets `flags 0x100` from [`summary.encrypted`](nra/nra-core/src/delta.rs:250) |
| SHM world-writable, default on | [`shm_open(..., 0o666)`](nra/nra-core/src/shm_cache.rs:105), [`NRA_SHM_CACHE` default true](nra/nra-core/src/beta_reader.rs:346) |
| Registry tar path unsanitized, unbounded `read_to_end` | [`upload_handler()`](nra/nra-registry-server/src/main.rs:64) |
| Unbounded parser allocations / `unwrap` on untrusted lengths | [`BetaReader::open()`](nra/nra-core/src/beta_reader.rs:184), [`VarintManifest::deserialize()`](nra/nra-core/src/varint_manifest.rs:232), [`check_archive_integrity()`](nra/nra-core/src/recovery.rs:61) |
| Python wheel has no deps/extras; `nra_datasets` eagerly imports torch | [`pyproject.toml`](nra/nra-python/pyproject.toml:20), [`nra_datasets/__init__.py`](nra/nra-python/nra_datasets/__init__.py:28) |
| CI fmt/clippy `continue-on-error`, no pytest | [`ci.yml`](nra/.github/workflows/ci.yml:34) |

Physical header stays **32 bytes** ([`HEADER_SIZE`](nra/nra-core/src/format.rs:3), [`NraHeader`](nra/nra-core/src/format.rs:17)). Do not implement the 8 KB bloom header from [`specification_v1.md`](nra/docs/specs/specification_v1.md) (v3 layout is a non-goal).

---

## Decision 1 — AES-GCM nonce + AAD

**Choice:** per-block 96-bit CSPRNG nonce in the existing ciphertext prefix; AAD binds archive UUID + block offset; no header-layout change.

On-disk block (unchanged framing, already used by writers):

```text
[nonce 12][ciphertext || tag 16]
```

Nonce bytes:

| Offset | Size | Value |
| --- | --- | --- |
| 0..12 | 12 | `OsRng` / `getrandom` 96-bit nonce, unique per `encrypt_block` call |

Do **not** store an extra archive nonce in [`NraHeader`](nra/nra-core/src/format.rs:17). Archive identity is the existing 16-byte [`BetaManifest.uuid`](nra/nra-core/src/manifest.rs:517) / flat UUID. Cross-instance uniqueness comes from CSPRNG, not from [`NONCE_COUNTER`](nra/nra-core/src/crypto.rs:20). Two writer processes can no longer mint the same counter nonce for the same key.

AAD (new writes, `crypto_version = 1`):

```text
AAD = b"NRA1" || uuid[16] || block_offset_le_u64
```

- `b"NRA1"` — domain separation, not a format-version bump.
- `uuid` — prevents moving a valid block into another archive with the same key.
- `block_offset` — prevents splicing a valid block to another offset in the same archive.

API contract (documented break of the two-arg crypto helpers):

- [`encrypt_block(data, key)`](nra/nra-core/src/crypto.rs:30) → `encrypt_block(data, key, aad)`; nonce generated inside, prepended as today.
- [`decrypt_block(data, key)`](nra/nra-core/src/crypto.rs:55) → `decrypt_block(data, key, aad)`.
- [`decrypt_block_inplace()`](nra/nra-core/src/crypto.rs:77) must pass the same AAD, not `&[]`.
- Writers ([`BetaWriter`](nra/nra-core/src/beta_writer.rs:77), [`StreamBetaWriter::flush_current_block()`](nra/nra-core/src/stream_writer.rs:134)) pass AAD using the UUID that will be written to the manifest and the actual file offset of the block.

Compatibility with old encrypted archives:

- Add `crypto_version: u8` to [`BetaSummary`](nra/nra-core/src/manifest.rs:521) with `#[serde(default)]` → `0`.
- Flat/varint: new flag bit `0x200` = AAD v1; keep `0x100` = encrypted.
- `crypto_version == 0` and no `0x200`: decrypt with **empty AAD** (legacy). Do not dual-try AAD vs empty on the same block (no auth-oracle loop).
- New encrypted writes set `crypto_version = 1` and `0x200`. Old readers cannot open new encrypted archives — documented crypto break, unencrypted archives unchanged.
- [`StreamBetaWriter::finalize()`](nra/nra-core/src/stream_writer.rs:167) must set [`summary.encrypted`](nra/nra-core/src/manifest.rs:529) (today it does not).

Do not add a new KDF, header slot, or nonce-coordination service.

---

## Decision 2 — Ordinary `read_file` vs recovery

**Choice:** forbid silent holographic/zero fallback on the ordinary read path; keep the public signature; recovery stays explicit.

[`BetaReader::read_file()`](nra/nra-core/src/beta_reader.rs:517) returns the `Err` from [`read_file_inner()`](nra/nra-core/src/beta_reader.rs:538). It must not call [`get_holographic_fallback()`](nra/nra-core/src/self_healing.rs:55). Same rule for [`read_file_into()`](nra/nra-core/src/beta_reader.rs:1221), [`read_file_by_index()`](nra/nra-core/src/beta_reader.rs:1376), [`read_files_batched()`](nra/nra-core/src/beta_reader.rs:734), and Python [`BetaArchive.read_file()`](nra/nra-python/src/lib.rs:163) / [`NraArchive.read_file()`](nra/nra-python/src/lib.rs:89). Never `unwrap_or_default()` on dataset bytes.

Explicit recovery API (keep, do not invent a new subsystem):

| API | Role |
| --- | --- |
| [`check_archive_integrity()`](nra/nra-core/src/recovery.rs:30) | report only |
| [`recover_archive()`](nra/nra-core/src/recovery.rs:189) | rebuild from intact files; must use the strict `read_file` |
| [`get_holographic_fallback()`](nra/nra-core/src/self_healing.rs:55) | opt-in only |
| Python [`read_file_holographic()`](nra/nra-python/src/lib.rs:269) | opt-in only |

Public signature of `read_file(&self, file_id: &str) -> io::Result<Vec<u8>>` is preserved. **Behavioral break:** corruption/missing block → error, not neighbor bytes or zeros. Document in CHANGELOG after tests pass. Training pipelines that relied on silent zeros must call the holographic API or `recover_archive`.

---

## Decision 3 — Encrypted delta append: BLOCK

**Choice:** `BLOCK` with an explicit error. Do not implement encrypted append in Phase 0.

Correct encrypted append needs a shared nonce/AAD context, ciphertext CRC, key presence, and mixed-flag invariants. That is a new crypto protocol on top of [`delta_pack_with_block_size()`](nra/nra-core/src/delta.rs:52), which today compresses plaintext and can still stamp `flags 0x100`. Security criterion forbids shipping a half-encrypt path.

Contract:

- If [`summary.encrypted`](nra/nra-core/src/manifest.rs:529) **or** any file/chunk flag `0x100` is set → [`delta_pack()`](nra/nra-core/src/delta.rs:36) / [`nra.delta_pack()`](nra/nra-python/src/lib.rs:1119) / CLI delta return `io::ErrorKind::InvalidInput` (`"encrypted delta append is not supported"`). Archive bytes must be unchanged (fail before write).
- Unencrypted delta stays as-is.
- Re-pack with [`BetaWriter`](nra/nra-core/src/beta_writer.rs) is the supported way to add files to an encrypted archive.

---

## Decision 4 — SHM: default off, `0o600`, opt-in env

**Choice:** default off; create with `0o600`; enable only via env.

- [`NRA_SHM_CACHE`](nra/nra-core/src/beta_reader.rs:346): unset / `0` / `false` → no SHM (default). `1` / `true` → opt-in.
- [`shm_open` create mode](nra/nra-core/src/shm_cache.rs:105): `0o600` (owner UID only). Never `0o666`.
- Multi-user: a world-writable decompressed-block cache is a local data leak. Default off means DataLoader workers do not share cache unless the same user explicitly opts in. `0o600` keeps opt-in segments private to the creator UID.
- If `EEXIST` and the existing segment is not owned by the current euid or is group/other-writable → do not attach; log and fall back to process-local cache. Do not `shm_unlink` foreign segments.
- WASM stub unchanged.

---

## Decision 5 — Registry tar limits

**Choice:** sanitize every entry path; cap per-entry and total decoded bytes; refuse traversal and non-regular types.

In [`upload_handler()`](nra/nra-registry-server/src/main.rs:22):

| Rule | Limit / action |
| --- | --- |
| Archive `name` | keep current reject of `/`, `\`, `..`, NUL, empty |
| Entry type | accept regular files only; **reject** symlink, hardlink, device, fifo, dir-as-file |
| Path | reject empty, NUL, `\`, absolute (`/`, `C:`), any `..` segment, `//` |
| Path length | ≤ 4096 bytes |
| Per-entry decoded size | ≤ 64 MiB; error before/while `read_to_end` |
| Total decoded size | ≤ 512 MiB per upload (independent of [`MAX_UPLOAD_SIZE`](nra/nra-registry-server/src/main.rs:20) = 10 GiB compressed body) |
| Entry count | ≤ 100_000 |

On violation: `400 Bad Request`, no partial `.nra` left behind (delete `out_path` on failure). Do not follow links. Registry remains frozen as a product (roadmap non-goal); this is a hardening of the existing binary only.

---

## Decision 6 — Bound allocations

**Choice:** hard caps on every untrusted length; malformed → `io::Error` / `InvalidData`, never panic/OOM.

Shared constants (one module, e.g. next to [`format.rs`](nra/nra-core/src/format.rs) or a tiny `limits` block — not a new crate):

| Cap | Value | Applied in |
| --- | --- | --- |
| `MAX_MANIFEST_BYTES` | 64 MiB | [`NraReader::open()`](nra/nra-core/src/reader.rs:27) (replace 1 GiB), [`BetaReader::open()`](nra/nra-core/src/beta_reader.rs:184) (missing today) |
| `MAX_COMPRESSED_BLOCK` | 32 MiB | [`NraReader`](nra/nra-core/src/reader.rs:84) (replace 512 MiB), beta block load, [`recovery.rs`](nra/nra-core/src/recovery.rs:61) |
| `MAX_UNCOMPRESSED_BLOCK` | 64 MiB | decompress output / `original_size` for a solid block |
| `MAX_FILE_ORIGINAL` | 4 GiB | file reconstruct |
| `MAX_VARINT_LANDMARKS` | `MAX_MANIFEST_BYTES / 8` | [`varint_manifest.rs`](nra/nra-core/src/varint_manifest.rs:232) before `Vec::with_capacity` |
| `MAX_VARINT_DATA` | `MAX_MANIFEST_BYTES` | `varint_data_size` |
| `MAX_PATH` | 4096 | string table / file ids |
| `MAX_VARINT_BYTES` | 10 | already overflow-checked in [`decode_varint_u64()`](nra/nra-core/src/varint_manifest.rs:45); keep |

Parser rules:

- Check `header.manifest_size`, `records_size`, `landmarks_count`, `varint_data_size`, `compressed_size`, `original_size` **before** `vec![0; n]` / `with_capacity`.
- Replace `try_into().unwrap()` on untrusted slices in [`NraHeader::from_bytes()`](nra/nra-core/src/format.rs:63), [`FlatManifest`](nra/nra-core/src/manifest.rs:669), [`VarintManifest`](nra/nra-core/src/varint_manifest.rs:224), [`BetaReader::open()`](nra/nra-core/src/beta_reader.rs:220) with length checks + `Err`.
- Truncated / oversize / wraparound → `InvalidData`, no panic.
- Fuzz/malformed fixtures are in-tree unit tests; a full fuzz harness is optional and must not block Phase 0 if the fixtures exist.

---

## Decision 7 — Python package extras

**Choice:** empty required deps; extras optional; clean-wheel gate is `import nra` without torch.

[`pyproject.toml`](nra/nra-python/pyproject.toml) :

| Extra | Packages | Why optional |
| --- | --- | --- |
| *(required)* | none | wheel is the PyO3 cdylib |
| `torch` | `torch` | [`nra_datasets.pytorch`](nra/nra-python/nra_datasets/pytorch.py) |
| `hf` | `datasets` | [`hf_adapter.py`](nra/nra-python/nra_datasets/hf_adapter.py) (already lazy) |
| `numpy` | `numpy` | [`lensing.py`](nra/nra-python/nra_datasets/lensing.py) |
| `jax` / `tf` | `jax` / `tensorflow` | [`tf_jax.py`](nra/nra-python/nra_datasets/tf_jax.py) (already lazy) |
| `all` | union of the above | convenience |

Phase 0 code contract for the wheel (still not a new subsystem):

- [`nra_datasets/__init__.py`](nra/nra-python/nra_datasets/__init__.py:28) must not eagerly import torch. Re-export pytorch/hf/jax symbols lazily so `import nra_datasets` works on a bare wheel.
- Clean-wheel check: empty venv → `pip install dist/*.whl` → `python -c "import nra"` succeeds; torch/datasets/numpy **not** installed.
- Mandatory pytest: tests that run on the bare wheel (`nra-python/tests/test_pure_python.py`, `test_hf_adapter.py`, plus a smoke `import nra`). Tests that need `torch` skip unless extra is present (`pytest.importorskip("torch")`). Do not pull torch into required deps to make CI green.

---

## Decision 8 — CI gates (no scope expansion)

**Choice:** make existing fmt/clippy/test mandatory; add bare-wheel pytest; do not enable GPU/FUSE/eBPF/all-features.

In [`ci.yml`](nra/.github/workflows/ci.yml) only:

| Gate | Command | Mandatory |
| --- | --- | --- |
| fmt | `cargo fmt --all -- --check` | yes; **remove** `continue-on-error` |
| clippy | `cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings` | yes; **remove** `continue-on-error`; default features only |
| rust tests | `cargo test --workspace --exclude nra-python --all-targets` | yes (already) |
| python compile | `python3 -m compileall nra-python` | yes |
| pytest | `python3 -m pytest -q nra-python/tests` after installing the job’s wheel | yes; skips extras via `importorskip` |
| whitespace | `git diff --check` | yes |

Out of Phase 0 CI: `--all-features`, fuse/ebpf/cuda jobs, PyPI publish, benchmark claims, expanding [`build_test.yml`](nra/.github/workflows/build_test.yml) matrix. Keep `nra-python` clippy excluded unless it already passes without new allow-lists (do not grow warning debt).

---

## Non-goals

- GUI
- v3 / 64-byte+bloom header layout from [`specification_v1.md`](nra/docs/specs/specification_v1.md)
- GPU / GDS / nvcomp / FUSE / eBPF as product work
- Benchmark marketing or README number updates
- Obsidian write
- Encrypted delta implementation
- New codecs, ANN, MCP/RAG, Registry product revival
- Git-history token purge (отдельный hygiene-шаг)

---

## Breaking changes (unavoidable)

1. **Crypto write format for new encrypted archives:** AAD v1; old binaries cannot decrypt new ciphertext. Legacy empty-AAD reads stay for `crypto_version = 0`.
2. **`encrypt_block` / `decrypt_block` signatures** gain `aad`.
3. **Behavioral:** [`read_file()`](nra/nra-core/src/beta_reader.rs:517) errors on corruption instead of zeros/neighbor data. Signature unchanged.
4. **Behavioral:** [`delta_pack()`](nra/nra-core/src/delta.rs:36) errors on encrypted archives.
5. **Behavioral:** SHM off unless `NRA_SHM_CACHE=1`; create mode `0o600`.
6. **Python:** `import nra_datasets` no longer implies torch; `nra_datasets.pytorch` needs extra `torch`.

Unencrypted read/write of existing archives remains compatible. Header 32-byte layout unchanged.

---

## Handoff → decision → files → regression tests

| # | Handoff item | Decision | Primary files | Regression tests (must fail before fix, pass after) |
| --- | --- | --- | --- | --- |
| 1 | Token purge | hygiene-шаг, not this ADR | — | — |
| 2 | Unique AES-GCM nonce + AAD | D1 | [`crypto.rs`](nra/nra-core/src/crypto.rs), [`beta_writer.rs`](nra/nra-core/src/beta_writer.rs), [`stream_writer.rs`](nra/nra-core/src/stream_writer.rs), [`beta_reader.rs`](nra/nra-core/src/beta_reader.rs), [`manifest.rs`](nra/nra-core/src/manifest.rs), [`gpu_decompress.rs`](nra/nra-core/src/gpu_decompress.rs), [`recovery.rs`](nra/nra-core/src/recovery.rs) | Two writer “processes” (reset/no shared counter) produce distinct nonces for the same key+plaintext; AAD mismatch fails; block-offset splice fails; legacy empty-AAD fixture still decrypts; new archive sets `crypto_version=1` |
| 3 | Bound allocations | D6 | [`format.rs`](nra/nra-core/src/format.rs), [`reader.rs`](nra/nra-core/src/reader.rs), [`beta_reader.rs`](nra/nra-core/src/beta_reader.rs), [`manifest.rs`](nra/nra-core/src/manifest.rs), [`varint_manifest.rs`](nra/nra-core/src/varint_manifest.rs), [`recovery.rs`](nra/nra-core/src/recovery.rs) | Header `manifest_size = 1 GiB` → error; varint `landmarks_count` huge → error not alloc; truncated varint → error not panic; recovery oversize `compressed_size` → error |
| 4 | No silent `read_file` fallback | D2 | [`beta_reader.rs`](nra/nra-core/src/beta_reader.rs), [`self_healing.rs`](nra/nra-core/src/self_healing.rs), [`nra-python/src/lib.rs`](nra/nra-python/src/lib.rs) | Mutated block: `read_file` is `Err`; result is not zeros and not neighbor bytes; `read_file_holographic` / `get_holographic_fallback` still callable |
| 5 | Encrypted `StreamBetaWriter` roundtrip | D1 | [`stream_writer.rs`](nra/nra-core/src/stream_writer.rs) | `set_encryption_key` + finalize + `BetaReader` decrypt equals plaintext; `summary.encrypted == true` |
| 6 | Encrypted delta | D3 BLOCK | [`delta.rs`](nra/nra-core/src/delta.rs), [`nra-python/src/lib.rs`](nra/nra-python/src/lib.rs), [`nra-cli/src/main.rs`](nra/nra-cli/src/main.rs) | Encrypted archive + `delta_pack` → error; file mtime/bytes unchanged; unencrypted delta still works |
| 7 | Registry tar sanitize + limits | D5 | [`nra-registry-server/src/main.rs`](nra/nra-registry-server/src/main.rs) | `../etc/passwd`, symlink, 65 MiB entry, 513 MiB total → 400; normal small tar still packs |
| 8 | SHM protect/disable | D4 | [`shm_cache.rs`](nra/nra-core/src/shm_cache.rs), [`beta_reader.rs`](nra/nra-core/src/beta_reader.rs) | Default: no `shm_open`; `NRA_SHM_CACHE=1`: mode `0o600`; `0o666` is absent from create path |
| 9 | Python extras + clean wheel | D7 | [`pyproject.toml`](nra/nra-python/pyproject.toml), [`nra_datasets/__init__.py`](nra/nra-python/nra_datasets/__init__.py) | Fresh venv, no torch: `import nra` OK; `pytest nra-python/tests` skip extras, no collect-error |
| 10 | CI mandatory gates | D8 | [`ci.yml`](nra/.github/workflows/ci.yml) | No `continue-on-error` on fmt/clippy; pytest step present; default-features only |

---

## Brief for code role — patch order 1→10

Do not push. Do not print or copy secrets. Do not implement encrypted delta. Do not change header size.

1. **Hygiene (not this ADR):** token revoke/purge — skip here; do not touch git history in these patches.
2. **Crypto primitive:** rewrite [`crypto.rs`](nra/nra-core/src/crypto.rs) — CSPRNG 12-byte nonce, AAD argument, drop [`NONCE_COUNTER`](nra/nra-core/src/crypto.rs:20); unit tests for uniqueness, wrong AAD, legacy empty AAD helper used only by the reader when `crypto_version == 0`.
3. **Writer/reader wiring:** pass AAD (`NRA1`\|\|uuid\|\|offset) from [`beta_writer.rs`](nra/nra-core/src/beta_writer.rs), [`stream_writer.rs`](nra/nra-core/src/stream_writer.rs), [`beta_reader.rs`](nra/nra-core/src/beta_reader.rs), [`recovery.rs`](nra/nra-core/src/recovery.rs); set `crypto_version` / `0x200`; set [`StreamBetaWriter` `summary.encrypted`](nra/nra-core/src/stream_writer.rs:167); add encrypted stream roundtrip test.
4. **Allocation caps:** introduce shared limits; gate [`BetaReader::open()`](nra/nra-core/src/beta_reader.rs:184), varint, recovery, tighten [`reader.rs`](nra/nra-core/src/reader.rs); replace untrusted `unwrap`; add malformed fixtures.
5. **Strict `read_file`:** delete fallback call in [`read_file()`](nra/nra-core/src/beta_reader.rs:532); keep holographic API opt-in; add mutation test (error ≠ zeros ≠ neighbor).
6. **Block encrypted delta:** early return in [`delta_pack_with_block_size()`](nra/nra-core/src/delta.rs:56) before any write; CLI/Python propagate; test unchanged bytes.
7. **Registry tar:** path sanitize + type filter + 64 MiB / 512 MiB / 100k caps; cleanup `out_path` on error; handler tests or a small integration test with crafted tar bytes.
8. **SHM:** default off; `0o600`; refuse foreign/world-writable attach.
9. **Python package:** extras in [`pyproject.toml`](nra/nra-python/pyproject.toml); lazy [`nra_datasets/__init__.py`](nra/nra-python/nra_datasets/__init__.py); `importorskip` in torch tests; document clean-wheel commands.
10. **CI:** [`ci.yml`](nra/.github/workflows/ci.yml) — drop `continue-on-error`, add compileall + pytest on the built wheel, `git diff --check`. Then run the handoff command set (clippy/test **without** `--all-features`). Update [`CHANGELOG.md`](nra/CHANGELOG.md) only after those commands are reproducible.

Done when: mutated archives fail verification; bounded malformed inputs error; no silent zeros on `read_file`; encrypted stream roundtrip passes; encrypted delta is refused; SHM is opt-in `0o600`; clean wheel imports; fmt/clippy/pytest are red on regression.
