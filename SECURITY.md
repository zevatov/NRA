# Security Policy

> **Project Status — Archived / End-of-Life (December 2026):**
> Active product development and security maintenance of **NRA (Neural Ready Archive)** have officially ended. This repository is preserved as an **archived R&D prototype and systems engineering postmortem**. No active security response SLA or new releases are provided.

## Supported Versions

| Version | Distribution | Security & Maintenance Status |
| :--- | :--- | :--- |
| **`2.7.0`** *(final research snapshot)* | GitHub `main` source only *(never published to PyPI or crates.io)* | **Archived / Maintenance Frozen** — includes Phase 0/1 security hardening from the Sept–Oct 2026 audit |
| **`1.0.2` / `1.0.3`** *(April–May 2026)* | PyPI (`pip install nra`), Git tags `v1.0.2` / `v1.0.3`, branch `archive/v1-legacy` | **End-of-Life / Unsupported** — lacks all `2.7.0` security fixes; do **not** use on untrusted inputs or confidential data |
| **`< 1.0`** | Historical prototypes | **Unsupported** |

## What Was Hardened in the `2.7.0` Source Snapshot

During the September–October 2026 security and correctness audit ([`docs/NRA_AUDIT_PLAN_2026-09-30.md`](docs/NRA_AUDIT_PLAN_2026-09-30.md), 177 findings), the following defenses were implemented and verified by regression tests (`nra-core/tests/security_p0.rs`, `nra-cli/tests/`):

- **Authenticated Per-Block Encryption (`crypto.rs`):** AES-256-GCM writes use 96-bit CSPRNG nonces and bind Additional Authenticated Data (`AAD = "NRA1" || archive_uuid || block_offset_le_u64`, `crypto_version = 1`, header flag `0x200`) to prevent cross-archive and cross-offset block splicing. Encrypted `delta_pack` append is explicitly rejected.
- **Fail-Closed Integrity & Extraction (`QA-B1`, `QA-B2`, `QA-B4`, `P0-01`):**
  - Extraction enforces strict relative path confinement (`safe_relative_path`) against zip-slip / path traversal (`..`, absolute paths, Windows drive prefixes) and aborts non-zero on error.
  - Ordinary reads (`BetaReader::read_file` and sibling APIs) return hard `Err` on corruption or authentication failure; lossy/zero fallback requires explicit opt-in.
  - `nra-cli verify-beta` validates canonical embedded manifests and per-chunk BLAKE3 digests.
- **Bounded Parser & Decompression Allocations (`limits.rs`, `P0-05`, `P0-06`):** Enforces explicit caps (`MAX_MANIFEST_BYTES = 64 MiB`, `MAX_COMPRESSED_BLOCK_BYTES = 32 MiB`, `MAX_UNCOMPRESSED_BLOCK_BYTES = 64 MiB`, `MAX_FILE_BYTES = 4 GiB`, `MAX_PATH_BYTES = 4096`) so malformed inputs return errors rather than triggering panics or OOMs.
- **Shared-Memory & Upload Hardening:** POSIX SHM cache is strictly opt-in (`NRA_SHM_CACHE=1`), created with mode `0o600`, and refuses foreign or group/world-writable segments; `nra-registry-server` tar uploads enforce entry/size caps and path sanitization.
- **Credential Hygiene:** Hardcoded token literals from early scratch benchmark scripts were purged from history and replaced with environment-only lookups (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`).

## Known Architectural Security Limitations (Unresolved by Design at EOL)

Anyone inspecting or reusing this research codebase should account for the following constraints:

1. **Plaintext & Unauthenticated Manifest:** While solid-block payloads can be encrypted with AES-256-GCM, the archive header and manifest remain unencrypted and unauthenticated — exposing file paths, byte sizes, block offsets, and unkeyed BLAKE3 chunk hashes. Do **not** store sensitive filenames or low-entropy secrets in `.nra` archives on untrusted storage.
2. **Unverified Windows Runtime (`QA-B3` / `P0-08`):** Unix `cfg` guards were added for `shm_cache`, but full runtime security verification on Windows was not completed prior to project archival.
3. **Legacy PyPI Package (`nra==1.0.2`):** The package on PyPI predates all Phase 0/1 audit fixes above and remains published solely for historical reproducibility. For production encrypted ML streaming, use actively maintained standards such as **Lightning LitData** (`FernetEncryption`) or **Lance v2** over KMS-backed object storage.

## Vulnerability Disclosure

Because NRA is archived and no longer actively maintained or deployed as a supported product, there is no active bug bounty or patch SLA. If you identify a critical issue affecting archived public artifacts (such as the legacy PyPI package or public benchmark datasets), please contact the maintainer via GitHub (`@zevatov`) rather than posting exploit details publicly.
