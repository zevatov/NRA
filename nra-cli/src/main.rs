use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use nra_core::{BetaWriter, NraReader, NraWriter};
use std::fs;
use std::path::{Path, PathBuf};

mod converter;

#[derive(Parser)]
#[command(author, version, about = "Neural Ready Archive (NRA) CLI", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Pack a directory into an .nra archive
    Pack {
        /// Input directory containing files to pack
        #[arg(short, long)]
        input: PathBuf,

        /// Output .nra file path
        #[arg(short, long)]
        output: PathBuf,

        /// Name of the dataset/archive
        #[arg(short, long, default_value = "NRA Dataset")]
        name: String,

        /// Optimization mode: "speed" (default, per-file) or "size" (chunked solid compression)
        #[arg(long, default_value = "speed")]
        optimize_for: String,
    },
    /// Unpack an .nra archive into a directory
    Unpack {
        /// Input .nra archive
        #[arg(short, long)]
        input: PathBuf,

        /// Output directory to extract files into
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Display information about an .nra archive
    Info {
        /// Input .nra archive
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Convert an existing dataset archive (.tar, .zip) into NRA format directly
    Convert {
        /// Input archive (.tar.gz, .zip)
        #[arg(short, long)]
        input: PathBuf,

        /// Output .nra file path
        #[arg(short, long)]
        output: PathBuf,

        /// Name of the dataset/archive
        #[arg(short, long, default_value = "Converted Dataset")]
        name: String,

        /// Compression codec to use: "zstd", "lz4", "none" or "dynamic"
        #[arg(long, default_value = "zstd")]
        codec: String,

        /// Zstd compression level (1-22), only used if codec is zstd
        #[arg(long, default_value = "3")]
        zstd_level: i32,

        /// Store files without compression (raw mode) for maximum read speed on NVMe
        #[arg(long)]
        raw_mode: bool,
    },
    /// Mount an .nra archive as a local filesystem (requires FUSE)
    Mount {
        /// Input .nra archive
        #[arg(short, long)]
        input: PathBuf,

        /// Mount point (directory)
        #[arg(short, long)]
        mountpoint: PathBuf,
    },
    /// Append new files to an existing .nra BETA archive
    Append {
        /// Input directory containing new files to append
        #[arg(short, long)]
        input: PathBuf,

        /// Target .nra archive to modify in-place
        #[arg(short, long)]
        archive: PathBuf,

        /// Encrypt the archive blocks (uses NRA_ENCRYPTION_KEY env var)
        #[arg(long)]
        encrypt: bool,
    },
    /// Pack a directory into an .nra BETA archive (with Content-Defined Deduplication)
    PackBeta {
        /// Input directory containing files to pack
        #[arg(short, long)]
        input: PathBuf,

        /// Output .nra file path
        #[arg(short, long)]
        output: PathBuf,

        /// Name of the dataset/archive
        #[arg(short, long, default_value = "NRA BETA Dataset")]
        name: String,

        /// Encrypt the archive blocks (uses NRA_ENCRYPTION_KEY env var)
        #[arg(long)]
        encrypt: bool,

        /// Compression codec to use: "zstd", "lz4", "none" or "dynamic"
        #[arg(long, default_value = "zstd")]
        codec: String,

        /// Zstd compression level (1-22), only used if codec is zstd
        #[arg(long, default_value = "3")]
        zstd_level: i32,

        /// Train a Zstd dictionary for better compression of small files
        #[arg(long)]
        dictionary: bool,

        /// Store files without compression (raw mode) for maximum read speed on NVMe
        #[arg(long)]
        raw_mode: bool,

        /// Optional path to embeddings JSON file for Gravitational Lensing Layout sorting
        #[arg(long)]
        lensing_sort: Option<PathBuf>,
    },
    /// Stream a specific file from a remote BETA archive over HTTP
    StreamBeta {
        /// HTTP URL to the .nra archive
        #[arg(short, long)]
        url: String,

        /// File ID to extract
        #[arg(short, long)]
        file_id: String,

        /// Optional output path to save the file
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Unpack an NRA BETA archive into a directory
    UnpackBeta {
        /// Input .nra BETA archive
        #[arg(short, long)]
        input: PathBuf,

        /// Output directory to extract files into
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Display detailed information about an NRA BETA archive
    InfoBeta {
        /// Input .nra BETA archive
        #[arg(short, long)]
        input: PathBuf,

        /// Show verbose list of all files
        #[arg(long)]
        verbose: bool,
    },
    /// Verify integrity of an NRA BETA archive (CRC32 + BLAKE3 check on every chunk)
    VerifyBeta {
        /// Input .nra BETA archive to verify
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Check details of archive block integrity and detect corrupted bytes
    CheckBeta {
        /// Input .nra BETA archive to check
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Recover corrupted blocks and reconstruct the manifest (Self-Healing)
    RecoverBeta {
        /// Input .nra BETA archive to recover
        #[arg(short, long)]
        input: PathBuf,

        /// Recovered output .nra file
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Push a directory to a remote NRA Registry server via tar streaming
    Push {
        /// Input directory containing files to pack
        #[arg(short, long)]
        input: PathBuf,

        /// Server URL for the upload endpoint (e.g. http://127.0.0.1:3000/api/v1/upload/my_dataset)
        #[arg(short, long)]
        url: String,
    },
    /// Optimize a BETA archive by grouping hot files and packing them uncompressed
    OptimizeBetaHot {
        /// Input .nra archive path
        #[arg(short, long)]
        input: PathBuf,

        /// Output optimized .nra archive path
        #[arg(short, long)]
        output: PathBuf,

        /// Path to JSON file containing a list of hot file IDs
        #[arg(short, long)]
        hot_list: PathBuf,
    },
}

fn collect_files_recursive(
    base_dir: &Path,
    current_dir: &Path,
    files: &mut Vec<(String, PathBuf)>,
) -> Result<()> {
    if current_dir.is_dir() {
        for entry in fs::read_dir(current_dir)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                collect_files_recursive(base_dir, &path, files)?;
            } else if file_type.is_file() {
                // symlink-записи file_type().is_symlink() не проходят ветку is_file(),
                // поэтому петли и внешние цели не обходятся (F090)
                if let Ok(rel_path) = path.strip_prefix(base_dir) {
                    let file_id = rel_path.to_string_lossy().to_string();
                    nra_core::limits::safe_relative_path(&file_id)
                        .with_context(|| format!("unsafe file id from path {file_id:?}"))?;
                    files.push((file_id, path));
                }
            }
        }
    }
    Ok(())
}

/// Safe id-based extraction target inside `output`, rejecting symlink escape.
fn safe_extract_path(output: &Path, file_id: &str) -> Result<PathBuf> {
    let rel = nra_core::limits::safe_relative_path(file_id)
        .with_context(|| format!("unsafe file id {file_id:?}"))?;
    let out_path = output.join(rel);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    // Канонический родитель обязан оставаться внутри канонического output:
    // защищает от заранее подложенных symlink-каталогов внутри output (F028).
    let canon_out = output
        .canonicalize()
        .unwrap_or_else(|_| output.to_path_buf());
    let mut check_dir: PathBuf = out_path.parent().unwrap_or(output).to_path_buf();
    if let Ok(c) = check_dir.canonicalize() {
        check_dir = c;
    }
    if !check_dir.starts_with(&canon_out) {
        anyhow::bail!(
            "Extraction path {:?} escapes output directory {:?}",
            out_path,
            canon_out
        );
    }
    // Файл не создаём здесь: вызывающая сторона пишет через write_confined_file
    Ok(out_path)
}

/// Write file contents without following a pre-existing symlink at the target path.
/// Fail-closed (QA-B2): существующий обычный файл или leaf-symlink не удаляются и
/// не перезаписываются молча — ошибка AlreadyExists. Существующие каталоги
/// создаются выше по safe_extract_path; TOCTOU-окно между проверкой и записью
/// остаётся (openat2 недоступен на macOS) — модель угроз «trusted local output dir».
fn write_confined_file(out_path: &Path, data: &[u8]) -> Result<()> {
    match out_path.symlink_metadata() {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                anyhow::bail!(
                    "Refusing to overwrite existing symlink {} (extract to a clean directory)",
                    out_path.display()
                );
            }
            Err(anyhow::Error::new(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!(
                    "Refusing to overwrite existing file {} (extract to a clean directory)",
                    out_path.display()
                ),
            )))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => fs::write(out_path, data)
            .with_context(|| format!("Failed to write file {}", out_path.display())),
        Err(e) => Err(anyhow::Error::new(e)),
    }
}

fn pack_dir(input: &Path, output: &Path, name: &str, optimize_for: &str) -> Result<()> {
    if !input.is_dir() {
        anyhow::bail!("Input must be a directory");
    }

    let mode = match optimize_for.to_lowercase().as_str() {
        "size" => nra_core::OptimizationMode::Size,
        "speed" => nra_core::OptimizationMode::Speed,
        _ => anyhow::bail!("Invalid optimization mode. Use 'speed' or 'size'."),
    };

    println!(
        "📦 Packing directory: {} (Mode: {:?})",
        input.display(),
        mode
    );
    let mut writer = NraWriter::new();
    writer.set_mode(mode);
    writer.set_name(name);

    let mut files = Vec::new();
    collect_files_recursive(input, input, &mut files)?;

    let mut count = 0;
    for (file_id, path) in files {
        let data = fs::read(&path)?;
        writer.add_file(&file_id, &data)?;
        count += 1;
    }

    if count == 0 {
        anyhow::bail!(
            "❌ Cannot pack archive: input directory contains 0 files. Aborting to prevent empty archives."
        );
    }

    writer.save(output)?;
    println!(
        "✅ Successfully packed {} files into {}",
        count,
        output.display()
    );
    Ok(())
}

fn unpack_archive(input: &Path, output: &Path) -> Result<()> {
    println!("📦 Unpacking archive: {}", input.display());

    if !output.exists() {
        fs::create_dir_all(output)?;
    } else if !output.is_dir() {
        anyhow::bail!("Output must be a directory");
    }

    let mut reader = NraReader::open(input)?;
    let mut count = 0;

    let file_ids: Vec<String> = reader
        .file_ids()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    for file_id in file_ids {
        let data = reader.read_file(&file_id)?;
        let out_path = safe_extract_path(output, &file_id)?;
        write_confined_file(&out_path, &data)?;
        count += 1;
    }

    println!(
        "✅ Successfully unpacked {} files to {}",
        count,
        output.display()
    );
    Ok(())
}

fn info_archive(input: &Path) -> Result<()> {
    let reader = NraReader::open(input).context("Failed to open archive")?;
    let manifest = reader.manifest();

    println!("=== NRA Archive Info ===");
    println!("Name: {}", manifest.summary.name);
    println!("Version: {}", manifest.version);
    println!("Total files: {}", manifest.summary.total_files);

    println!("\nFiles:");
    for file in &manifest.files {
        println!(
            "  - {} (Compressed: {} bytes, Original: {} bytes, CRC32: {:08X})",
            file.id, file.compressed_size, file.original_size, file.crc32
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn pack_beta(
    input: &Path,
    output: &Path,
    name: &str,
    encrypt: bool,
    codec_str: &str,
    zstd_level: i32,
    use_dictionary: bool,
    raw_mode: bool,
    lensing_sort: Option<PathBuf>,
) -> Result<()> {
    if !input.is_dir() {
        anyhow::bail!("Input must be a directory");
    }

    println!(
        "🧬 Packing directory with NRA BETA (CDC Dedup): {}",
        input.display()
    );

    let mut writer = BetaWriter::new();
    writer.set_name(name);
    writer.set_raw_mode(raw_mode);

    let codec = match codec_str.to_lowercase().as_str() {
        "lz4" => nra_core::codec::Codec::Lz4,
        "zstd" => nra_core::codec::Codec::Zstd,
        "none" => nra_core::codec::Codec::None,
        "dynamic" => nra_core::codec::Codec::Dynamic,
        _ => anyhow::bail!("Invalid codec: {}", codec_str),
    };
    if !raw_mode {
        writer.set_codec(codec);
    }
    writer.set_zstd_level(zstd_level);

    if encrypt {
        if let Some(key) = nra_core::crypto::key_from_env()? {
            writer.set_encryption_key(key);
            println!("🔒 Encryption enabled.");
        } else {
            anyhow::bail!(
                "--encrypt flag passed, but NRA_ENCRYPTION_KEY environment variable is not set."
            );
        }
    }

    let mut count = 0;
    let mut files = Vec::new();
    collect_files_recursive(input, input, &mut files)?;

    if files.is_empty() {
        anyhow::bail!(
            "❌ Cannot pack archive: input directory contains 0 files. Aborting to prevent empty archives."
        );
    }

    if let Some(embeddings_path) = lensing_sort {
        println!(
            "🔮 Applying Gravitational Lensing Layout (Hilbert Curve sorting) using: {:?}",
            embeddings_path
        );
        let content = fs::read_to_string(embeddings_path)?;
        let embeddings_dict: std::collections::HashMap<String, Vec<f32>> = serde_json::from_str(&content)
            .context("Failed to parse embeddings JSON. Expected a dictionary mapping file IDs to float vectors.")?;

        let file_ids: Vec<String> = files.iter().map(|(fid, _)| fid.clone()).collect();
        let sorted_file_ids = nra_core::lensing::sort_by_lensing(&file_ids, &embeddings_dict, 16);

        let mut path_map = std::collections::HashMap::new();
        for (fid, path) in &files {
            path_map.insert(fid.clone(), path.clone());
        }

        let mut sorted_files = Vec::new();
        for fid in sorted_file_ids {
            if let Some(p) = path_map.get(&fid) {
                sorted_files.push((fid.clone(), p.clone()));
            }
        }
        files = sorted_files;
        println!("🔮 Gravitational Lensing sorting completed. Semantic layout preserved.");
    }

    use rayon::prelude::*;

    // Process in batches of 1000 to prevent OOM on massive datasets
    for chunk in files.chunks(1000) {
        // Нечитаемый файл — ошибка, а не тихий пустой файл (F091);
        // повреждённый embedding — тоже ошибка канонизации (QA-B1)
        let results = chunk
            .par_iter()
            .map(|(file_id, path)| {
                let data = fs::read(path)
                    .map_err(|e| anyhow::anyhow!("Failed to read {}: {e}", path.display()))?;
                if raw_mode {
                    nra_core::dedup::chunk_data_raw(file_id, &data).map_err(anyhow::Error::from)
                } else {
                    nra_core::dedup::chunk_data(file_id, &data).map_err(anyhow::Error::from)
                }
            })
            .collect::<Result<Vec<_>>>()?;

        for (recipe, chunks) in results {
            writer.add_prechunked(recipe, chunks)?;
            count += 1;
        }
    }

    writer.print_stats();

    if use_dictionary {
        println!("🧠 Training Zstd dictionary...");
        writer
            .train_dictionary(110 * 1024)
            .unwrap_or_else(|e| println!("⚠️ Failed to train dictionary: {}", e));
    }

    writer.save(output)?;
    println!(
        "✅ Successfully packed {} files into {} (BETA mode)",
        count,
        output.display()
    );
    Ok(())
}

fn stream_beta(url: &str, file_id: &str, output: Option<PathBuf>) -> Result<()> {
    println!("☁️  Streaming file '{}' from: {}", file_id, url);

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        use nra_core::AsyncBetaReader;
        use nra_registry::HttpRandomAccess;
        use std::time::Instant;

        let start_time = Instant::now();
        let streamer = HttpRandomAccess::new(url);

        let reader = AsyncBetaReader::open(streamer, None).await.context(
            "Failed to open remote archive. Ensure the URL supports HTTP Range requests.",
        )?;

        let manifest_time = start_time.elapsed();
        println!("✅ Manifest fetched in {:?}", manifest_time);

        let data = reader
            .read_file(file_id)
            .await
            .with_context(|| format!("Failed to read file '{}'", file_id))?;

        let fetch_time = start_time.elapsed() - manifest_time;
        println!(
            "🚀 Successfully fetched {} bytes in {:?}",
            data.len(),
            fetch_time
        );

        if let Some(out_path) = output {
            fs::write(&out_path, &data)?;
            println!("💾 Saved to: {}", out_path.display());
        } else {
            println!(
                "👀 Content Preview:\n{}",
                String::from_utf8_lossy(&data[..data.len().min(500)])
            );
        }

        Ok::<(), anyhow::Error>(())
    })?;

    Ok(())
}

fn check_beta_archive(input: &Path) -> Result<()> {
    println!(
        "🩺 Scanning NRA BETA archive blocks for integrity: {}",
        input.display()
    );
    let report = nra_core::recovery::check_archive_integrity(input)?;

    println!("\n📊 NRA Integrity Scan Results:");
    println!("   Total chunks in manifest: {}", report.total_chunks);
    println!("   Verified intact chunks:   {}", report.verified_chunks);
    println!(
        "   Corrupted chunks:          {}",
        report.corrupted_chunks.len()
    );

    if !report.corrupted_chunks.is_empty() {
        println!("\n🚨 Corrupted Chunks Details:");
        for (hash, idx, reason) in &report.corrupted_chunks {
            println!(
                "     - Chunk #{} (hash: {}) : {}",
                idx,
                nra_core::recovery::to_hex(hash),
                reason
            );
        }
    }

    println!("\n   Total files in manifest:  {}", report.total_files);
    println!("   Intact files (recoverable): {}", report.intact_files);
    println!(
        "   Corrupted files (isolated):  {}",
        report.corrupted_files.len()
    );

    if !report.corrupted_files.is_empty() {
        println!("\n🚨 Corrupted Files (references missing chunks):");
        for (file_id, reason) in &report.corrupted_files {
            println!("     - {} : {}", file_id, reason);
        }
    }

    if report.corrupted_chunks.is_empty() && report.corrupted_files.is_empty() {
        println!("\n✅ All block checks passed. The archive is 100% healthy.");
        Ok(())
    } else {
        // Ненулевой exit при corruption: CI и скрипты не должны верить exit 0 (F092)
        anyhow::bail!(
            "Archive has {} corrupted chunk(s), {} corrupted file(s). Run 'nra-cli recover-beta -i <archive> -o <recovered>' to reconstruct.",
            report.corrupted_chunks.len(),
            report.corrupted_files.len()
        );
    }
}

fn recover_beta_archive(input: &Path, output: &Path) -> Result<()> {
    nra_core::recovery::recover_archive(input, output)?;
    Ok(())
}

fn optimize_beta_hot(input: &Path, output: &Path, hot_list_path: &Path) -> Result<()> {
    println!(
        "🔥 Optimizing BETA archive: {} -> {}",
        input.display(),
        output.display()
    );
    let content = fs::read_to_string(hot_list_path).context("Failed to read hot list JSON file")?;
    let hot_files: Vec<String> = serde_json::from_str(&content)
        .context("Failed to parse hot list JSON file. Must be a JSON array of strings.")?;
    println!("   Hot files count: {}", hot_files.len());
    nra_core::optimize_archive_hot(input, output, hot_files)
        .context("Failed to optimize hot archive")?;
    println!("✅ Hot optimization completed successfully!");
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Pack {
            input,
            output,
            name,
            optimize_for,
        } => pack_dir(&input, &output, &name, &optimize_for)?,
        Commands::Unpack { input, output } => unpack_archive(&input, &output)?,
        Commands::Info { input } => info_archive(&input)?,
        Commands::Convert {
            input,
            output,
            name,
            codec,
            zstd_level,
            raw_mode,
        } => converter::convert_archive(&input, &output, &name, &codec, zstd_level, raw_mode)?,
        Commands::Mount { input, mountpoint } => mount_archive(&input, &mountpoint)?,
        Commands::Append {
            input,
            archive,
            encrypt,
        } => append_archive(&input, &archive, encrypt)?,
        Commands::PackBeta {
            input,
            output,
            name,
            encrypt,
            codec,
            zstd_level,
            dictionary,
            raw_mode,
            lensing_sort,
        } => pack_beta(
            &input,
            &output,
            &name,
            encrypt,
            &codec,
            zstd_level,
            dictionary,
            raw_mode,
            lensing_sort,
        )?,
        Commands::StreamBeta {
            url,
            file_id,
            output,
        } => stream_beta(&url, &file_id, output)?,
        Commands::UnpackBeta { input, output } => unpack_beta(&input, &output)?,
        Commands::InfoBeta { input, verbose } => info_beta(&input, verbose)?,
        Commands::VerifyBeta { input } => verify_beta_archive(&input)?,
        Commands::CheckBeta { input } => check_beta_archive(&input)?,
        Commands::RecoverBeta { input, output } => recover_beta_archive(&input, &output)?,
        Commands::Push { input, url } => push_directory(&input, &url)?,
        Commands::OptimizeBetaHot {
            input,
            output,
            hot_list,
        } => optimize_beta_hot(&input, &output, &hot_list)?,
    }

    Ok(())
}

fn unpack_beta(input: &Path, output: &Path) -> Result<()> {
    println!("📦 Unpacking BETA archive: {}", input.display());

    if !output.exists() {
        fs::create_dir_all(output).context("Failed to create output directory")?;
    } else if !output.is_dir() {
        anyhow::bail!("Output must be a directory");
    }

    use nra_core::beta_reader::BetaReader;
    let reader = BetaReader::open(input).context("Failed to open BETA archive")?;
    let mut count = 0;

    let file_ids = reader.file_ids().to_vec();
    for file_id in file_ids {
        let data = reader
            .read_file(&file_id)
            .with_context(|| format!("Failed to read file {}", file_id))?;
        let out_path = safe_extract_path(output, &file_id)?;
        write_confined_file(&out_path, &data)?;
        count += 1;
    }

    println!(
        "✅ Successfully unpacked {} files to {}",
        count,
        output.display()
    );
    Ok(())
}

fn info_beta(input: &Path, verbose: bool) -> Result<()> {
    use nra_core::beta_reader::BetaReader;
    let reader = BetaReader::open(input).context("Failed to open BETA archive")?;
    let manifest = reader.manifest();

    println!("=== NRA BETA Archive Info ===");
    println!("Name: {}", manifest.summary.name);
    println!("Version: {}", manifest.version);
    println!("Total files: {}", manifest.files.len());

    let total_original: u64 = manifest.files.iter().map(|f| f.original_size).sum();
    let total_stored: u64 = manifest.chunk_table.iter().map(|c| c.compressed_size).sum();

    println!("Total chunks: {}", manifest.chunk_table.len());
    println!("Original size: {:.2} MB", total_original as f64 / 1e6);
    println!("Stored size: {:.2} MB", total_stored as f64 / 1e6);

    if total_original > 0 {
        let ratio = total_original as f64 / total_stored as f64;
        println!("Compression ratio: {:.2}x", ratio);
    }

    println!(
        "Dictionary: {}",
        if manifest.dictionary.is_some() {
            "Yes"
        } else {
            "No"
        }
    );
    println!(
        "Encrypted: {}",
        if manifest.summary.encrypted {
            "Yes"
        } else {
            "No"
        }
    );

    if verbose {
        println!("\nFiles:");
        for file in &manifest.files {
            println!(
                "  - {} (Original: {} bytes, Chunks: {})",
                file.id,
                file.original_size,
                file.chunks.len()
            );
        }
    }

    Ok(())
}

fn append_archive(input: &Path, archive: &Path, encrypt: bool) -> Result<()> {
    if !input.is_dir() {
        anyhow::bail!("Input must be a directory");
    }
    if !archive.is_file() {
        anyhow::bail!("Target archive must exist to append to it");
    }

    if encrypt {
        anyhow::bail!("encrypted delta append is not supported");
    }

    println!(
        "➕ Appending new files from {:?} into existing archive {:?}",
        input, archive
    );

    let mut count = 0;
    let mut new_files_data: Vec<(String, Vec<u8>)> = Vec::new();

    // Рекурсивный обход с относительными id: подкаталоги больше не теряются (F095)
    let mut files = Vec::new();
    collect_files_recursive(input, input, &mut files)?;

    // Дубликаты id внутри партии и против существующего архива — ошибка до записи (F095/F008)
    let reader = nra_core::beta_reader::BetaReader::open(archive)
        .context("Failed to open target archive")?;
    let existing: std::collections::HashSet<String> = reader.file_ids().iter().cloned().collect();
    drop(reader);

    let mut seen = std::collections::HashSet::new();
    for (file_id, path) in files {
        if existing.contains(&file_id) {
            anyhow::bail!(
                "File id '{}' already exists in archive; refusing silent overwrite",
                file_id
            );
        }
        if !seen.insert(file_id.clone()) {
            anyhow::bail!("Duplicate file id '{}' in append batch", file_id);
        }
        let data = fs::read(&path).with_context(|| format!("Failed to read {}", path.display()))?;
        new_files_data.push((file_id, data));
        count += 1;
    }

    let slices: Vec<(&str, &[u8])> = new_files_data
        .iter()
        .map(|(id, data)| (id.as_str(), data.as_slice()))
        .collect();

    let new_chunks = nra_core::delta::delta_pack(archive, &slices)?;

    println!(
        "✅ Successfully appended {} files (added {} new unique chunks) to {:?}",
        count, new_chunks, archive
    );

    Ok(())
}

#[cfg(all(target_family = "unix", feature = "fuse"))]
fn mount_archive(input: &Path, mountpoint: &Path) -> Result<()> {
    use nra_core::beta_reader::BetaReader;
    use nra_core::fuse::NraFuse;

    if !input.is_file() {
        anyhow::bail!("Input must be a valid .nra file");
    }

    if !mountpoint.exists() {
        fs::create_dir_all(mountpoint)?;
    } else if !mountpoint.is_dir() {
        anyhow::bail!("Mountpoint must be a directory");
    }

    println!("🚀 Mounting NRA archive: {:?}", input);
    println!("📂 Mountpoint: {:?}", mountpoint);
    println!("💡 Press Ctrl+C to unmount and exit.");

    let reader = BetaReader::open(input)?;
    let fuse_fs = NraFuse::new(reader);

    let options = vec![
        fuser::MountOption::RO,
        fuser::MountOption::FSName("nra".to_string()),
        fuser::MountOption::AutoUnmount,
    ];

    fuser::mount2(fuse_fs, mountpoint, &options)?;

    Ok(())
}

#[cfg(any(not(target_family = "unix"), not(feature = "fuse")))]
fn mount_archive(_input: &Path, _mountpoint: &Path) -> Result<()> {
    anyhow::bail!(
        "❌ FUSE mounting support was compiled out. Rebuild nra-cli with --features=fuse to enable it."
    );
}

fn push_directory(input: &Path, url: &str) -> Result<()> {
    if !input.is_dir() {
        anyhow::bail!("Input must be a directory");
    }

    println!("🚀 Pushing directory to {url}...");

    let temp_tar = std::env::current_dir()?.join(format!("nra_push_{}.tar", std::process::id()));
    println!("📦 Creating temporary tar archive at {:?}", temp_tar);
    let tar_file = fs::File::create(&temp_tar)?;
    let mut builder = tar::Builder::new(tar_file);
    builder.append_dir_all(".", input)?;
    builder.into_inner()?;
    println!("✅ Tar archive created.");

    let client = reqwest::blocking::Client::new();
    let tar_data = fs::File::open(&temp_tar)?;

    println!("📡 Sending POST request...");
    let res = client
        .post(url)
        .header("Content-Type", "application/x-tar")
        .body(tar_data)
        .send()?;

    if res.status().is_success() {
        println!("✅ Successfully pushed dataset.");
    } else {
        println!("❌ Server returned error: {}", res.status());
        println!("{}", res.text().unwrap_or_default());
    }

    let _ = fs::remove_file(temp_tar);

    Ok(())
}

fn verify_beta_archive(input: &Path) -> Result<()> {
    use nra_core::beta_reader::BetaReader;
    use std::time::Instant;

    println!("🔍 Verifying NRA BETA archive: {}", input.display());
    let start = Instant::now();

    let reader = BetaReader::open(input).context("Failed to open BETA archive")?;
    let manifest = reader.manifest().clone();

    let total_files = manifest.files.len();
    if total_files == 0 {
        anyhow::bail!("❌ Archive contains 0 files — this is an empty/corrupted archive.");
    }

    println!("   Files: {}", total_files);
    println!("   Chunks: {}", manifest.chunk_table.len());
    println!("   Verifying all files (CRC32 block integrity + size check)...\n");

    let mut verified_files = 0u64;
    let mut verified_bytes = 0u64;

    let mut hash_failures: Vec<String> = Vec::new();

    for (i, file_record) in manifest.files.iter().enumerate() {
        // read_file() internally verifies CRC32 on every compressed block it touches,
        // and checks that reconstructed size matches manifest.original_size
        let data = match reader.read_file(&file_record.id) {
            Ok(d) => d,
            Err(e) => {
                // Раньше здесь был ранний bail с exit 2 без диагностики остальных файлов;
                // теперь копим все отказы и отдаём полный отчёт с ненулевым exit (F093)
                hash_failures.push(format!("file #{} '{}': {}", i, file_record.id, e));
                continue;
            }
        };

        if data.len() as u64 != file_record.original_size {
            hash_failures.push(format!(
                "size mismatch for '{}': manifest says {} bytes, got {} bytes",
                file_record.id,
                file_record.original_size,
                data.len()
            ));
            continue;
        }

        // Phase 1b: BLAKE3 по фактическому содержимому. Wire-контракт (QA-B4):
        // writer хэширует каждый CDC-чанк канонического потока ОТДЕЛЬНО
        // (dedup::chunk_data), полного файлового хэша в манифесте нет —
        // значит verify честно проверяет КАЖДЫЙ чанк, а не изобретает
        // full-file claim. Консистентность recipe↔payload: конкатенация
        // чанков обязана воспроизводить канонический поток байт-в-байт,
        // иначе recipe и payload-хранилище разъехались. Вход канонизации —
        // тот же, что у writer'а: embedding-файлы сверяются транспонированными
        // (QA-B1); повреждённый embedding (длина не кратна 4) — отказ, а не
        // тихий откат к сырым байтам. Память bounded: один чанк за раз.
        let canonical = match nra_core::dedup::canonical_bytes(&file_record.id, &data) {
            Ok(c) => c,
            Err(e) => {
                hash_failures.push(format!("file #{} '{}': {}", i, file_record.id, e));
                continue;
            }
        };

        // Flat-манифест (все файлы ровно по 1 чанку — beta_writer::can_use_flat)
        // не имеет chunk_table: чанк файла == весь канонический поток, поэтому
        // BLAKE3 канонических байт обязан совпасть с единственным хэшем recipe.
        // MsgPack-манифест: per-chunk сверка через read_chunk (хранилище чанков)
        // плюс конкатенация чанков против канонического потока.
        if reader.flat_manifest_bytes.is_some() {
            if file_record.chunks.len() != 1 {
                hash_failures.push(format!(
                    "file #{} '{}': flat manifest must hold exactly 1 chunk, got {}",
                    i,
                    file_record.id,
                    file_record.chunks.len()
                ));
                continue;
            }
            let computed: [u8; 32] = blake3::hash(&canonical).into();
            if computed != file_record.chunks[0] {
                hash_failures.push(format!(
                    "content hash mismatch for '{}' (BLAKE3)",
                    file_record.id
                ));
            }
        } else {
            let mut cursor = 0usize;
            let mut file_failed = false;
            for (chunk_idx, expected_hash) in file_record.chunks.iter().enumerate() {
                let chunk_bytes = match reader.read_chunk(expected_hash) {
                    Ok(c) => c,
                    Err(e) => {
                        hash_failures.push(format!(
                            "file #{} '{}': chunk #{}: {}",
                            i, file_record.id, chunk_idx, e
                        ));
                        file_failed = true;
                        break;
                    }
                };
                let computed: [u8; 32] = blake3::hash(&chunk_bytes).into();
                if computed != *expected_hash {
                    hash_failures.push(format!(
                        "content hash mismatch for '{}' chunk #{} of {} (BLAKE3)",
                        file_record.id,
                        chunk_idx,
                        file_record.chunks.len()
                    ));
                    file_failed = true;
                    break;
                }
                let end = match cursor.checked_add(chunk_bytes.len()) {
                    Some(e) if e <= canonical.len() => e,
                    _ => {
                        hash_failures.push(format!(
                            "recipe/payload divergence for '{}' at chunk #{}: chunk sizes exceed canonical length {}",
                            file_record.id,
                            chunk_idx,
                            canonical.len()
                        ));
                        file_failed = true;
                        break;
                    }
                };
                if &canonical[cursor..end] != chunk_bytes.as_slice() {
                    hash_failures.push(format!(
                        "recipe/payload divergence for '{}' at chunk #{}: chunk bytes differ from canonical stream",
                        file_record.id, chunk_idx
                    ));
                    file_failed = true;
                    break;
                }
                cursor = end;
            }
            if file_failed {
                continue;
            }
            if cursor != canonical.len() {
                hash_failures.push(format!(
                    "recipe/payload divergence for '{}': chunks cover {} of {} canonical bytes",
                    file_record.id,
                    cursor,
                    canonical.len()
                ));
                continue;
            }
        }

        verified_bytes += data.len() as u64;
        verified_files += 1;

        if (i + 1) % 100 == 0 || i + 1 == total_files {
            eprint!(
                "\r   [{}/{}] files verified ({:.1} MB)",
                i + 1,
                total_files,
                verified_bytes as f64 / 1e6
            );
        }
    }
    eprintln!();

    // Phase 2: chunk-table coverage — каждый хэш файла обязан существовать в таблице
    let chunk_table: std::collections::HashSet<[u8; 32]> =
        manifest.chunk_table.iter().map(|c| c.hash).collect();
    let mut missing_refs = 0usize;
    for file_record in &manifest.files {
        for h in &file_record.chunks {
            if !chunk_table.contains(h) {
                missing_refs += 1;
                hash_failures.push(format!(
                    "file '{}' references chunk {} missing from chunk table",
                    file_record.id,
                    nra_core::recovery::to_hex(h)
                ));
            }
        }
    }
    let _ = missing_refs;

    let elapsed = start.elapsed();
    if !hash_failures.is_empty() {
        eprintln!(
            "\n❌ VERIFICATION FAILED ({} issue(s)):",
            hash_failures.len()
        );
        for f in hash_failures.iter().take(20) {
            eprintln!("   - {f}");
        }
        if hash_failures.len() > 20 {
            eprintln!("   ... and {} more", hash_failures.len() - 20);
        }
        anyhow::bail!(
            "Archive integrity check failed: {} of {} files damaged",
            hash_failures.len(),
            total_files
        );
    }

    println!("\n✅ VERIFICATION PASSED");
    println!(
        "   {} files OK (CRC32 block integrity + per-chunk BLAKE3 + size match)",
        verified_files
    );
    println!(
        "   {} chunk table entries consistent with file references",
        manifest.chunk_table.len()
    );
    println!(
        "   {:.2} MB verified in {:.2}s",
        verified_bytes as f64 / 1e6,
        elapsed.as_secs_f64()
    );
    println!("   Archive is intact and ready for use.");

    Ok(())
}
