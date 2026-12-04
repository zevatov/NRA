use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use nra_core::beta_reader::BetaReader;
use nra_core::beta_writer::BetaWriter;
use rand::{Rng, SeedableRng};
use std::fs;
use std::path::PathBuf;
use tempfile::TempDir;

/// Generates a test dataset of N files, returning raw directory and compressed NRA archive.
fn create_test_dataset(num_files: usize, file_size: usize, encrypted: bool) -> (TempDir, PathBuf) {
    // Паника внутри бенчмарка допустима: это фикс- preparation, а не продукционный путь
    fn expect<T, E: std::fmt::Display>(r: Result<T, E>) -> T {
        r.unwrap_or_else(|e| panic!("setup failed: {e}"))
    }
    let tmp_dir = tempfile::tempdir().unwrap();
    let nra_path = tmp_dir.path().join("archive.nra");

    let mut writer = BetaWriter::new();
    writer.set_name("Benchmark Archive");

    let key = [0x42u8; 32];
    if encrypted {
        writer.set_encryption_key(key);
    }

    // Create random binary file contents
    let mut rng = rand::rngs::StdRng::seed_from_u64(42);

    for i in 0..num_files {
        let name = format!("file_{:04}.bin", i);
        let mut data = vec![0u8; file_size];
        rng.fill(&mut data[..]);

        // Write to filesystem
        fs::write(tmp_dir.path().join(&name), &data).unwrap();

        // Add to NRA
        expect(writer.add_file(&name, &data));
    }

    writer.save(&nra_path).unwrap();
    (tmp_dir, nra_path)
}

fn bench_random_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("random_access");

    for &num_files in &[100, 500, 2000] {
        let file_size = 4096; // 4 KB each
        let (temp_dir, nra_path) = create_test_dataset(num_files, file_size, false);

        // Generate random sequence of file reads
        let mut rng = rand::rngs::StdRng::seed_from_u64(1337);
        let target_files: Vec<String> = (0..100)
            .map(|_| format!("file_{:04}.bin", rng.gen_range(0..num_files)))
            .collect();

        // 1. Filesystem benchmark
        let fs_path = temp_dir.path().to_path_buf();
        let target_files_clone = target_files.clone();
        group.bench_with_input(
            BenchmarkId::new("raw_filesystem", num_files),
            &num_files,
            |b, _| {
                b.iter(|| {
                    for name in &target_files_clone {
                        let _data = fs::read(fs_path.join(name)).unwrap();
                    }
                });
            },
        );

        // 2. NRA Beta Reader benchmark
        let reader = BetaReader::open(&nra_path).unwrap();
        group.bench_with_input(
            BenchmarkId::new("nra_beta", num_files),
            &num_files,
            |b, _| {
                b.iter(|| {
                    for name in &target_files {
                        let _data = reader.read_file(name).unwrap();
                    }
                });
            },
        );
    }
    group.finish();
}

fn bench_sequential_scan(c: &mut Criterion) {
    let mut group = c.benchmark_group("sequential_scan");
    let num_files = 1000;
    let file_size = 4096;
    let (temp_dir, nra_path) = create_test_dataset(num_files, file_size, false);

    let file_names: Vec<String> = (0..num_files)
        .map(|i| format!("file_{:04}.bin", i))
        .collect();

    // 1. Filesystem scan
    let fs_path = temp_dir.path().to_path_buf();
    let file_names_clone = file_names.clone();
    group.bench_function("raw_filesystem", |b| {
        b.iter(|| {
            for name in &file_names_clone {
                let _data = fs::read(fs_path.join(name)).unwrap();
            }
        });
    });

    // 2. NRA scan
    let reader = BetaReader::open(&nra_path).unwrap();
    group.bench_function("nra_beta", |b| {
        b.iter(|| {
            for name in &file_names {
                let _data = reader.read_file(name).unwrap();
            }
        });
    });

    group.finish();
}

fn bench_encryption_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("encryption_overhead");
    let num_files = 500;
    let file_size = 4096;

    let (_temp_dir1, nra_plain) = create_test_dataset(num_files, file_size, false);
    let (_temp_dir2, nra_crypt) = create_test_dataset(num_files, file_size, true);

    let target_files: Vec<String> = (0..100).map(|i| format!("file_{:04}.bin", i)).collect();

    // 1. Unencrypted read
    let reader_plain = BetaReader::open(&nra_plain).unwrap();
    let target_files_clone = target_files.clone();
    group.bench_function("nra_plain", |b| {
        b.iter(|| {
            for name in &target_files_clone {
                let _data = reader_plain.read_file(name).unwrap();
            }
        });
    });

    // 2. Encrypted read
    let reader_crypt = BetaReader::open(&nra_crypt).unwrap();
    reader_crypt.set_decryption_key([0x42u8; 32]);
    group.bench_function("nra_encrypted", |b| {
        b.iter(|| {
            for name in &target_files {
                let _data = reader_crypt.read_file(name).unwrap();
            }
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_random_access,
    bench_sequential_scan,
    bench_encryption_overhead,
);
criterion_main!(benches);
