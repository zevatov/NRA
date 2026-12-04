//! NRA BETA Writer: CDC Dedup + Solid Block Compression.
//!
//! 1. Split each file into CDC chunks (FastCDC)
//! 2. Deduplicate identical chunks globally (BLAKE3)
//! 3. Group unique chunks into solid blocks (~4 MB each)
//! 4. Compress each block with Zstd (massive compression from solid context)
//! 5. Each chunk is addressable by (block_offset, inner_offset, size)

use crate::checksum::calc_crc32;
use crate::dedup::{ChunkStore, FileRecipe};
use crate::format::{HEADER_SIZE, NraHeader};
use crate::manifest::{BetaChunkRecord, BetaFileRecord, BetaManifest};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::codec::{self, Codec};
use crate::crypto;
use crate::metrics::Metrics;

pub struct BetaWriter {
    store: ChunkStore,
    recipes: Vec<FileRecipe>,
    name: String,
    encryption_key: Option<[u8; 32]>,
    codec: Codec,
    zstd_level: i32,
    pub metrics: Metrics,
    dictionary: Option<Vec<u8>>,
    pub raw_mode: bool,
    pub varint_manifest: bool,
    pub hot_files: std::collections::HashSet<String>,
}

impl Default for BetaWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BetaWriter {
    pub fn new() -> Self {
        Self {
            store: ChunkStore::new(),
            recipes: Vec::new(),
            name: "NRA BETA Dataset".to_string(),
            encryption_key: None,
            codec: Codec::Zstd,
            zstd_level: 3,
            metrics: Metrics::new(),
            dictionary: None,
            raw_mode: false,
            varint_manifest: false,
            hot_files: std::collections::HashSet::new(),
        }
    }

    pub fn set_hot_files(&mut self, files: Vec<String>) {
        self.hot_files = files.into_iter().collect();
    }

    pub fn set_varint_manifest(&mut self, enabled: bool) {
        self.varint_manifest = enabled;
    }

    pub fn set_raw_mode(&mut self, enabled: bool) {
        self.raw_mode = enabled;
        if enabled {
            self.codec = Codec::None;
        }
    }

    pub fn set_encryption_key(&mut self, key: [u8; 32]) {
        self.encryption_key = Some(key);
    }

    pub fn set_codec(&mut self, codec: Codec) {
        self.codec = codec;
    }

    pub fn set_zstd_level(&mut self, level: i32) {
        self.zstd_level = level;
    }

    pub fn set_dictionary(&mut self, dict: Vec<u8>) {
        self.dictionary = Some(dict);
    }

    pub fn train_dictionary(&mut self, max_dict_size: usize) -> Result<(), std::io::Error> {
        let mut samples = Vec::new();
        let mut total_size = 0;

        // Collect up to 1 MB of unique chunks as training data
        for (_, data) in self.store.iter_ordered() {
            samples.push(data.as_ref());
            total_size += data.len();
            if total_size > 1024 * 1024 {
                break;
            }
        }

        if samples.is_empty() {
            return Ok(());
        }

        let dict =
            zstd::dict::from_samples(&samples, max_dict_size).map_err(std::io::Error::other)?;

        self.dictionary = Some(dict);
        Ok(())
    }

    pub fn set_name(&mut self, name: &str) {
        self.name = name.to_string();
    }

    pub fn add_file(&mut self, id: &str, data: &[u8]) -> io::Result<()> {
        // Zip-slip guard at the writer boundary: no `..`, absolute or NUL ids
        crate::limits::safe_relative_path(id)?;
        let recipe = if self.raw_mode {
            let (recipe, chunks) = crate::dedup::chunk_data_raw(id, data)?;
            self.store.ingest_chunks(&recipe, chunks);
            recipe
        } else {
            self.store.ingest(id, data)?
        };
        self.recipes.push(recipe);
        Ok(())
    }

    pub fn add_prechunked(
        &mut self,
        recipe: FileRecipe,
        chunks: Vec<crate::dedup::Chunk>,
    ) -> io::Result<()> {
        // Same guard for pre-chunked ingestion (converter / pack-beta path)
        crate::limits::safe_relative_path(&recipe.file_id)?;
        self.store.ingest_chunks(&recipe, chunks);
        self.recipes.push(recipe);
        Ok(())
    }

    pub fn print_stats(&self) {
        let ratio = self.store.dedup_ratio();
        let unique = self.store.unique_chunk_count();
        let total_chunks: usize = self.recipes.iter().map(|r| r.chunk_hashes.len()).sum();
        eprintln!("📊 NRA BETA Dedup Stats:");
        eprintln!("   Files:         {}", self.recipes.len());
        eprintln!("   Total chunks:  {}", total_chunks);
        eprintln!(
            "   Unique chunks: {} ({:.1}% dedup)",
            unique,
            (1.0 - unique as f64 / total_chunks.max(1) as f64) * 100.0
        );
        eprintln!(
            "   Input bytes:   {:.2} MB",
            self.store.total_input_bytes as f64 / 1e6
        );
        eprintln!(
            "   Unique bytes:  {:.2} MB",
            self.store.total_unique_bytes as f64 / 1e6
        );
        eprintln!("   Dedup ratio:   {:.2}x", ratio);
    }

    pub fn save<P: AsRef<Path>>(mut self, path: P) -> io::Result<()> {
        let mut manifest = BetaManifest::new();
        manifest.summary.name = self.name.clone();
        manifest.summary.total_files = self.recipes.len() as u64;
        manifest.summary.total_chunks = self.store.unique_chunk_count() as u64;
        manifest.summary.dedup_ratio = self.store.dedup_ratio();
        manifest.summary.total_original_bytes = self.store.total_input_bytes;
        manifest.summary.encrypted = self.encryption_key.is_some();
        if self.encryption_key.is_some() {
            manifest.summary.crypto_version = crypto::CRYPTO_VERSION_AAD_V1;
        }
        let archive_uuid = manifest.uuid;

        // === Phase 1: Group chunks into solid blocks ===
        // Collect all unique chunks (zero-copy references to ChunkStore)
        let all_chunks: Vec<(&[u8; 32], &[u8])> = self.store.iter_ordered().collect();

        // Metamorphic Codec & Hot-Cold Tiering (v6.8)
        let mut hot_chunks_set = std::collections::HashSet::new();
        for recipe in &self.recipes {
            if self.hot_files.contains(&recipe.file_id) {
                for &hash in &recipe.chunk_hashes {
                    hot_chunks_set.insert(hash);
                }
            }
        }

        let mut hot_chunks = Vec::new();
        let mut compressible_chunks = Vec::new();
        let mut incompressible_chunks = Vec::new();

        for (hash, data) in all_chunks {
            if hot_chunks_set.contains(hash) {
                hot_chunks.push((hash, data));
            } else {
                let entropy = codec::calculate_entropy(data);
                if entropy <= 6.5 {
                    compressible_chunks.push((hash, data));
                } else {
                    incompressible_chunks.push((hash, data));
                }
            }
        }

        let hot_chunks_count = hot_chunks.len();
        let mut all_chunks = Vec::with_capacity(
            hot_chunks.len() + compressible_chunks.len() + incompressible_chunks.len(),
        );
        all_chunks.extend(hot_chunks);
        all_chunks.extend(compressible_chunks);
        all_chunks.extend(incompressible_chunks);

        let median_size = if self.recipes.is_empty() {
            0
        } else {
            let mut sizes: Vec<u64> = self.recipes.iter().map(|r| r.original_size).collect();
            sizes.sort_unstable();
            let mid = sizes.len() / 2;
            if sizes.len().is_multiple_of(2) {
                (sizes[mid - 1] + sizes[mid]) / 2
            } else {
                sizes[mid]
            }
        };
        // Assume batch_size = 32 as requested/defaulted
        let block_size = (median_size as usize * 32).clamp(256 * 1024, 8 * 1024 * 1024);

        // Group into blocks of ~block_size
        struct BlockPlan {
            chunk_indices: Vec<usize>, // indices into all_chunks
            is_hot: bool,
        }

        let mut block_plans: Vec<BlockPlan> = Vec::new();

        if hot_chunks_count > 0 {
            let mut current = BlockPlan {
                chunk_indices: Vec::new(),
                is_hot: true,
            };
            let mut current_size: usize = 0;
            for (i, chunk) in all_chunks.iter().enumerate().take(hot_chunks_count) {
                let chunk_size = chunk.1.len();
                current_size += chunk_size;
                current.chunk_indices.push(i);
                if current_size >= block_size {
                    block_plans.push(current);
                    current = BlockPlan {
                        chunk_indices: Vec::new(),
                        is_hot: true,
                    };
                    current_size = 0;
                }
            }
            if !current.chunk_indices.is_empty() {
                block_plans.push(current);
            }
        }

        let mut current = BlockPlan {
            chunk_indices: Vec::new(),
            is_hot: false,
        };
        let mut current_size: usize = 0;
        for (i, chunk) in all_chunks.iter().enumerate().skip(hot_chunks_count) {
            let chunk_size = chunk.1.len();
            current_size += chunk_size;
            current.chunk_indices.push(i);
            if current_size >= block_size {
                block_plans.push(current);
                current = BlockPlan {
                    chunk_indices: Vec::new(),
                    is_hot: false,
                };
                current_size = 0;
            }
        }
        if !current.chunk_indices.is_empty() {
            block_plans.push(current);
        }

        eprintln!("   Solid blocks:  {}", block_plans.len());

        // === Phase 2: Compress each block, record inner offsets ===
        struct CompressedBlock {
            data: Vec<u8>,
            crc32: u32,
            // (chunk_global_idx, inner_offset_in_block, raw_chunk_size)
            entries: Vec<(usize, u64, u64)>,
            codec: codec::Codec,
        }

        use rayon::prelude::*;

        let codec = self.codec;
        let zstd_level = self.zstd_level;
        let encryption_key = self.encryption_key;
        let dictionary = self.dictionary.as_deref();

        let mut compressed_blocks: Vec<CompressedBlock> = block_plans
            .par_iter()
            .map(|plan| {
                let mut raw_buffer = Vec::new();
                let mut entries = Vec::new();

                for &ci in &plan.chunk_indices {
                    let inner_offset = raw_buffer.len() as u64;
                    let chunk_data = &all_chunks[ci].1;
                    raw_buffer.extend_from_slice(chunk_data);
                    entries.push((ci, inner_offset, chunk_data.len() as u64));
                }

                // Dynamic Codec selection & Phase Transition (LZ4 Hot-Swap)
                let active_codec = if plan.is_hot {
                    codec::Codec::None
                } else if codec == codec::Codec::Dynamic {
                    let entropy = codec::calculate_entropy(&raw_buffer);
                    if entropy < 4.0 {
                        codec::Codec::Zstd
                    } else if entropy <= 6.5 {
                        codec::Codec::Lz4
                    } else {
                        codec::Codec::None
                    }
                } else {
                    codec
                };

                let compressed = codec::compress(&raw_buffer, active_codec, zstd_level, dictionary)
                    .expect("Compression failed");
                let crc32 = calc_crc32(&compressed);

                CompressedBlock {
                    data: compressed,
                    crc32,
                    entries,
                    codec: active_codec,
                }
            })
            .collect();

        let encrypting = encryption_key.is_some();
        let stored_len = |plain_len: usize| -> u64 {
            if encrypting {
                crypto::encrypted_stored_size(plain_len) as u64
            } else {
                plain_len as u64
            }
        };
        let total_stored: u64 = compressed_blocks
            .iter()
            .map(|b| stored_len(b.data.len()))
            .sum();

        manifest.summary.total_stored_bytes = total_stored;
        eprintln!(
            "   Stored bytes:  {:.2} MB (after dedup + solid Zstd)",
            total_stored as f64 / 1e6
        );

        // Check if we can write FlatManifest (NRA\x03)
        // All files must have exactly 1 chunk
        let can_use_flat =
            self.recipes.iter().all(|r| r.chunk_hashes.len() == 1) && self.dictionary.is_none();

        if can_use_flat {
            // Sort recipes by file_id for O(log n) binary search in string table!
            self.recipes.sort_by(|a, b| a.file_id.cmp(&b.file_id));

            // Build string table
            let mut string_table = Vec::new();
            let mut string_offsets = Vec::new();
            for recipe in &self.recipes {
                let offset = string_table.len() as u32;
                string_offsets.push(offset);
                string_table.extend_from_slice(recipe.file_id.as_bytes());
                string_table.push(0); // null terminator
            }

            let mut manifest_size = if self.varint_manifest {
                (128 + self.recipes.len() * 45 + string_table.len()) as u64
            } else {
                let records_size = (self.recipes.len() * 64) as u64;
                8256 + records_size + string_table.len() as u64
            };

            let mut manifest_bytes = Vec::new();

            for _ in 0..3 {
                // Recompute block offsets
                let block_sizes: Vec<u64> = compressed_blocks
                    .iter()
                    .map(|b| stored_len(b.data.len()))
                    .collect();
                let mut block_offsets = vec![0u64; block_sizes.len()];
                let mut current_offset = HEADER_SIZE as u64 + manifest_size;
                for (i, &size) in block_sizes.iter().enumerate() {
                    current_offset = (current_offset + 4095) & !4095;
                    block_offsets[i] = current_offset;
                    current_offset += size;
                }

                // u32-поля формата не должны молча усекаться: oversize — ошибка записи (F009)
                fn u32_of(v: u64, what: &str) -> io::Result<u32> {
                    u32::try_from(v).map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("{what} {v} does not fit u32"),
                        )
                    })
                }

                // Build chunk meta lookup
                // chunk_hash -> (block_offset, inner_offset, compressed_size, crc32, codec)
                let mut chunk_meta_lookup = HashMap::new();
                for (block_idx, block) in compressed_blocks.iter().enumerate() {
                    for &(ci, inner_offset, _) in &block.entries {
                        let hash = *all_chunks[ci].0;
                        chunk_meta_lookup.insert(
                            hash,
                            (
                                block_offsets[block_idx],
                                u32_of(inner_offset, "inner_offset")?,
                                u32_of(stored_len(block.data.len()), "compressed_size")?,
                                block.crc32,
                                block.codec,
                            ),
                        );
                    }
                }

                // Create flat file records
                let mut records = Vec::new();
                for (idx, recipe) in self.recipes.iter().enumerate() {
                    let chunk_hash = recipe.chunk_hashes[0];
                    let &(block_offset, inner_offset, compressed_size, crc32, active_codec) =
                        chunk_meta_lookup.get(&chunk_hash).unwrap();

                    if recipe.original_size > crate::limits::MAX_FILE_ORIGINAL {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "file '{}' original_size {} exceeds MAX_FILE_ORIGINAL",
                                recipe.file_id, recipe.original_size
                            ),
                        ));
                    }
                    let original_size = u32_of(recipe.original_size, "original_size")?;

                    let mut flags = active_codec.tag() as u32;
                    if encryption_key.is_some() {
                        flags |= crypto::FLAG_ENCRYPTED | crypto::FLAG_AAD_V1;
                    }

                    records.push(crate::manifest::FlatFileRecord {
                        hash: chunk_hash,
                        block_offset,
                        inner_offset,
                        original_size,
                        compressed_size,
                        crc32,
                        flags,
                        string_offset: string_offsets[idx],
                    });
                }

                let flat_manifest = crate::manifest::FlatManifest {
                    total_files: self.recipes.len() as u32,
                    total_chunks: self.store.unique_chunk_count() as u32,
                    total_original_bytes: self.store.total_input_bytes,
                    total_stored_bytes: total_stored,
                    records,
                    string_table: string_table.clone(),
                    uuid: archive_uuid,
                };

                manifest_bytes = if self.varint_manifest {
                    let varint_man =
                        crate::varint_manifest::VarintManifest::from_flat_manifest(&flat_manifest);
                    varint_man.serialize()
                } else {
                    flat_manifest.serialize()
                };

                if manifest_bytes.len() as u64 == manifest_size {
                    break;
                }
                manifest_size = manifest_bytes.len() as u64;
            }

            if let Some(key) = encryption_key {
                let block_sizes: Vec<u64> = compressed_blocks
                    .iter()
                    .map(|b| stored_len(b.data.len()))
                    .collect();
                let mut block_offsets = vec![0u64; block_sizes.len()];
                let mut current_offset = HEADER_SIZE as u64 + manifest_bytes.len() as u64;
                for (i, &size) in block_sizes.iter().enumerate() {
                    current_offset = (current_offset + 4095) & !4095;
                    block_offsets[i] = current_offset;
                    current_offset += size;
                }
                for (block, &offset) in compressed_blocks.iter_mut().zip(block_offsets.iter()) {
                    let aad = crypto::build_block_aad(&archive_uuid, offset);
                    block.data = crypto::encrypt_block(&block.data, &key, &aad)?;
                    block.crc32 = calc_crc32(&block.data);
                }
                fn u32_of(v: u64, what: &str) -> io::Result<u32> {
                    u32::try_from(v).map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("{what} {v} does not fit u32"),
                        )
                    })
                }
                let mut chunk_meta_lookup = HashMap::new();
                for (block_idx, block) in compressed_blocks.iter().enumerate() {
                    for &(ci, inner_offset, _) in &block.entries {
                        let hash = *all_chunks[ci].0;
                        chunk_meta_lookup.insert(
                            hash,
                            (
                                block_offsets[block_idx],
                                u32_of(inner_offset, "inner_offset")?,
                                u32_of(block.data.len() as u64, "compressed_size")?,
                                block.crc32,
                                block.codec,
                            ),
                        );
                    }
                }
                let mut records = Vec::new();
                for (idx, recipe) in self.recipes.iter().enumerate() {
                    let chunk_hash = recipe.chunk_hashes[0];
                    let &(block_offset, inner_offset, compressed_size, crc32, active_codec) =
                        chunk_meta_lookup.get(&chunk_hash).unwrap();
                    if recipe.original_size > crate::limits::MAX_FILE_ORIGINAL {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "file '{}' original_size {} exceeds MAX_FILE_ORIGINAL",
                                recipe.file_id, recipe.original_size
                            ),
                        ));
                    }
                    let original_size = u32_of(recipe.original_size, "original_size")?;
                    let mut flags = active_codec.tag() as u32;
                    flags |= crypto::FLAG_ENCRYPTED | crypto::FLAG_AAD_V1;
                    records.push(crate::manifest::FlatFileRecord {
                        hash: chunk_hash,
                        block_offset,
                        inner_offset,
                        original_size,
                        compressed_size,
                        crc32,
                        flags,
                        string_offset: string_offsets[idx],
                    });
                }
                let flat_manifest = crate::manifest::FlatManifest {
                    total_files: self.recipes.len() as u32,
                    total_chunks: self.store.unique_chunk_count() as u32,
                    total_original_bytes: self.store.total_input_bytes,
                    total_stored_bytes: total_stored,
                    records,
                    string_table: string_table.clone(),
                    uuid: archive_uuid,
                };
                manifest_bytes = if self.varint_manifest {
                    let varint_man =
                        crate::varint_manifest::VarintManifest::from_flat_manifest(&flat_manifest);
                    varint_man.serialize()
                } else {
                    flat_manifest.serialize()
                };
            }

            let header = NraHeader::new_with_block_size(
                manifest_bytes.len() as u64,
                HEADER_SIZE as u64 + manifest_bytes.len() as u64,
                block_size,
            );

            // Write flat manifest format
            let file = File::create(path)?;
            let mut writer = BufWriter::new(file);
            writer.write_all(&header.to_bytes())?;
            writer.write_all(&manifest_bytes)?;

            // Write blocks with page alignment
            let mut current_pos = HEADER_SIZE as u64 + manifest_bytes.len() as u64;
            for block in &compressed_blocks {
                let aligned_pos = (current_pos + 4095) & !4095;
                let block_padding = aligned_pos - current_pos;
                if block_padding > 0 {
                    let padding = vec![0u8; block_padding as usize];
                    writer.write_all(&padding)?;
                }
                writer.write_all(&block.data)?;
                self.metrics.record_bytes_written(block.data.len());
                current_pos = aligned_pos + block.data.len() as u64;
            }
            writer.flush()?;
            eprintln!("   Metrics: {:?}", self.metrics.snapshot());
            return Ok(());
        }

        // === Phase 3: Build file records ===
        for recipe in &self.recipes {
            manifest.files.push(BetaFileRecord {
                id: recipe.file_id.clone(),
                original_size: recipe.original_size,
                chunks: recipe.chunk_hashes.clone(),
            });
        }

        if let Some(dict) = &self.dictionary {
            use base64::{Engine as _, engine::general_purpose::STANDARD};
            manifest.dictionary = Some(STANDARD.encode(dict));
        }

        // === Phase 4: Build chunk_table ===
        // Each chunk stores: block_offset (placeholder 0), inner_offset, compressed_size (of whole block), original_size (of this chunk)
        // We need to emit chunks in the same global order as all_chunks.
        // Build a lookup: global_chunk_idx → (block_idx, inner_offset)
        let mut chunk_meta: Vec<(usize, u64)> = vec![(0, 0); all_chunks.len()]; // (block_idx, inner_offset)
        for (block_idx, block) in compressed_blocks.iter().enumerate() {
            for &(ci, inner_offset, _) in &block.entries {
                chunk_meta[ci] = (block_idx, inner_offset);
            }
        }

        for (ci, (hash, raw_data)) in all_chunks.iter().enumerate() {
            let (block_idx, inner_offset) = chunk_meta[ci];
            let block = &compressed_blocks[block_idx];
            manifest.chunk_table.push(BetaChunkRecord {
                hash: **hash,
                offset: 0, // placeholder — set during stabilization
                compressed_size: stored_len(block.data.len()),
                original_size: raw_data.len() as u64,
                crc32: block.crc32,
                inner_offset,
            });
        }

        // === Phase 5: Offset stabilization ===
        // All chunks in the same block must share the same offset value.
        // We track which block each chunk belongs to.
        let block_sizes: Vec<u64> = compressed_blocks
            .iter()
            .map(|b| stored_len(b.data.len()))
            .collect();
        let chunk_to_block: Vec<usize> = chunk_meta.iter().map(|(bi, _)| *bi).collect();

        // Stabilize offsets using raw MsgPack (NRA\x01), which is deterministic.
        // We write the raw MsgPack to disk (not Zstd-compressed) because offsets
        // must match the actual manifest size on disk. Raw MsgPack is still 3-5x
        // smaller than the legacy JSON format.
        //
        // NOTE: For footer-layout archives (StreamBetaWriter), Zstd compression
        // (NRA\x02) IS used because offsets are already known before writing.
        let mut raw_manifest_bytes =
            stabilize_beta_offsets(&mut manifest, &block_sizes, &chunk_to_block)?;

        if let Some(key) = encryption_key {
            let mut encrypted_block = vec![false; compressed_blocks.len()];
            for (ci, record) in manifest.chunk_table.iter().enumerate() {
                let bi = chunk_to_block[ci];
                if encrypted_block[bi] {
                    continue;
                }
                let aad = crypto::build_block_aad(&archive_uuid, record.offset);
                compressed_blocks[bi].data =
                    crypto::encrypt_block(&compressed_blocks[bi].data, &key, &aad)?;
                compressed_blocks[bi].crc32 = calc_crc32(&compressed_blocks[bi].data);
                encrypted_block[bi] = true;
            }
            for (ci, record) in manifest.chunk_table.iter_mut().enumerate() {
                let block = &compressed_blocks[chunk_to_block[ci]];
                record.crc32 = block.crc32;
                record.compressed_size = block.data.len() as u64;
            }
            raw_manifest_bytes =
                stabilize_beta_offsets(&mut manifest, &block_sizes, &chunk_to_block)?;
            let mut need_reencrypt = false;
            for (ci, record) in manifest.chunk_table.iter().enumerate() {
                let bi = chunk_to_block[ci];
                let expected = crypto::build_block_aad(&archive_uuid, record.offset);
                let _ = expected;
                if compressed_blocks[bi].data.len() as u64 != record.compressed_size {
                    need_reencrypt = true;
                    break;
                }
            }
            if need_reencrypt {
                return Err(io::Error::other(
                    "encrypted block size changed after CRC restabilization",
                ));
            }
        }

        let raw_manifest_size = raw_manifest_bytes.len();

        // Compress the stabilized manifest to NRA\x02
        let compressed_manifest_bytes = BetaManifest::compress_finalized(&raw_manifest_bytes)?;
        let compressed_manifest_size = compressed_manifest_bytes.len();

        let (manifest_bytes_to_write, actual_manifest_size, padding_len) =
            if compressed_manifest_size < raw_manifest_size {
                (
                    compressed_manifest_bytes,
                    compressed_manifest_size,
                    raw_manifest_size - compressed_manifest_size,
                )
            } else {
                (raw_manifest_bytes, raw_manifest_size, 0)
            };

        let data_section_offset = HEADER_SIZE as u64 + raw_manifest_size as u64;

        // The header stores the actual manifest size on disk
        let header = NraHeader::new_with_block_size(
            actual_manifest_size as u64,
            data_section_offset,
            block_size,
        );

        // === Phase 6: Write ===
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&header.to_bytes())?;
        writer.write_all(&manifest_bytes_to_write)?;

        // Write padding bytes so that the data section starts exactly at data_section_offset
        if padding_len > 0 {
            let padding = vec![0u8; padding_len];
            writer.write_all(&padding)?;
        }

        let mut current_pos = data_section_offset;
        for block in &compressed_blocks {
            let aligned_pos = (current_pos + 4095) & !4095;
            let block_padding = aligned_pos - current_pos;
            if block_padding > 0 {
                let padding = vec![0u8; block_padding as usize];
                writer.write_all(&padding)?;
            }
            writer.write_all(&block.data)?;
            self.metrics.record_bytes_written(block.data.len());
            current_pos = aligned_pos + block.data.len() as u64;
        }
        writer.flush()?;

        eprintln!("   Metrics: {:?}", self.metrics.snapshot());

        Ok(())
    }
}

fn stabilize_beta_offsets(
    manifest: &mut BetaManifest,
    block_sizes: &[u64],
    chunk_to_block: &[usize],
) -> io::Result<Vec<u8>> {
    // Offset stabilization uses raw MsgPack (serialize_for_stabilization) which is
    // deterministic — same data always produces same bytes. This avoids the Zstd
    // oscillation problem where compressed size fluctuates between iterations.
    // Once converged, we compress the final result with Zstd (compress_finalized).
    const MAX_ITERATIONS: usize = 8;

    for _ in 0..MAX_ITERATIONS {
        let trial = manifest.serialize_for_stabilization()?;
        let manifest_size = trial.len() as u64;
        let data_start = HEADER_SIZE as u64 + manifest_size;

        // Compute block offsets based on current (raw) manifest size
        let mut block_offsets = vec![0u64; block_sizes.len()];
        let mut offset = data_start;
        for (i, &size) in block_sizes.iter().enumerate() {
            offset = (offset + 4095) & !4095;
            block_offsets[i] = offset;
            offset += size;
        }

        let mut changed = false;
        for (ci, record) in manifest.chunk_table.iter_mut().enumerate() {
            let block_offset = block_offsets[chunk_to_block[ci]];
            if record.offset != block_offset {
                record.offset = block_offset;
                changed = true;
            }
        }

        if !changed {
            // Offsets converged on raw MsgPack. Now compress for on-disk format.
            // NOTE: The on-disk manifest (NRA\x02) will be smaller than the raw
            // MsgPack used during stabilization. This means the actual
            // data_section_offset in the header will be at a different position
            // than what the offsets assume. This is fine because:
            // - The header stores the REAL manifest_size (compressed)
            // - data_section_offset is recomputed from the compressed size
            //   AFTER this function returns (in save())
            // - The offsets stored in chunks point to absolute positions
            //   that are computed from the RAW manifest size, which matches
            //   what the writer uses for data layout
            return Ok(trial);
        }
    }

    Err(io::Error::other(
        "BETA manifest offset stabilization did not converge",
    ))
}

pub fn optimize_archive_hot<P: AsRef<Path>, Q: AsRef<Path>>(
    input_path: P,
    output_path: Q,
    hot_files: Vec<String>,
) -> io::Result<()> {
    let reader = crate::beta_reader::BetaReader::open(input_path.as_ref())?;
    let mut writer = BetaWriter::new();
    writer.set_name(&reader.manifest().summary.name);

    let mut is_varint = false;
    if let Some((offset, _)) = reader.flat_manifest_bytes
        && offset < reader.mmap.len()
    {
        let magic = &reader.mmap[offset..std::cmp::min(offset + 4, reader.mmap.len())];
        if magic == crate::varint_manifest::MANIFEST_MAGIC_V6 {
            is_varint = true;
        }
    }
    writer.set_varint_manifest(is_varint);

    let key_opt = *reader.decryption_key.read().unwrap();
    if let Some(key) = key_opt {
        writer.set_encryption_key(key);
    }

    for file_id in reader.file_ids() {
        let data = reader.read_file(file_id)?;
        writer.add_file(file_id, &data)?;
    }

    writer.set_hot_files(hot_files);
    writer.save(output_path)?;
    Ok(())
}
