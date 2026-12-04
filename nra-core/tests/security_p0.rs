//! Регрессии security/integrity пакета: zip-slip, bombs, u32-усечение,
//! битые манифесты и проверка целостности содержимого.

use std::io::Write as _;

// ---------- P0-01: safe_relative_path ----------

#[test]
fn safe_relative_path_rejects_traversal_ids() {
    for id in [
        "../escape.txt",
        "/tmp/nra-audit-abs/abs_tar.txt",
        "C:\\win\\evil.txt",
        "C:/win/evil.txt",
        "sub/../evil.txt",
        "nul\0byte",
        "dir/",
        "",
        ".",
        "..",
    ] {
        let err = nra_core::limits::safe_relative_path(id).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "id={id:?}");
    }
}

// ---------- P0-05: malformed-манифест не паникует ----------

#[test]
fn f000_panic_manifest_range_is_invalid_data_not_panic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f000_panic.nra");
    let mut f = std::fs::File::create(&path).unwrap();
    // 32-байтный заголовок NRA\0 v3: manifest_offset=32, manifest_size=48
    let mut header = [0u8; 32];
    header[0..4].copy_from_slice(b"NRA\0");
    header[4..6].copy_from_slice(&3u16.to_le_bytes());
    header[8..16].copy_from_slice(&32u64.to_le_bytes());
    header[16..24].copy_from_slice(&48u64.to_le_bytes());
    f.write_all(&header).unwrap();
    // 48-байтовый манифест NRA\x03 с records_size=0x00FFFFFF по смещению 28:
    // string_table_start = 48 + 0xFFFFFF >> размер буфера — раньше паника (exit 101)
    let mut manifest = vec![0u8; 48];
    manifest[0..4].copy_from_slice(b"NRA\x03");
    let records_size: u32 = 0x00FF_FFFF;
    manifest[28..32].copy_from_slice(&records_size.to_le_bytes());
    f.write_all(&manifest).unwrap();
    drop(f);

    let err = match nra_core::beta_reader::BetaReader::open(&path) {
        Err(e) => e,
        Ok(_) => panic!("malformed archive must be rejected"),
    };
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn f002_varint_total_files_bounded_by_varint_data() {
    use nra_core::varint_manifest::{MANIFEST_MAGIC_V6, VarintManifest};

    // total_files=u32::MAX при пустом varint_data: раньше with_capacity(4e9)
    // ронял процесс; теперь это InvalidData без гигабайтных аллокаций.
    let mut buf = Vec::new();
    buf.extend_from_slice(MANIFEST_MAGIC_V6);
    buf.extend_from_slice(&u32::MAX.to_le_bytes()); // total_files
    buf.extend_from_slice(&0u32.to_le_bytes()); // total_chunks
    buf.extend_from_slice(&0u64.to_le_bytes()); // total_original
    buf.extend_from_slice(&0u64.to_le_bytes()); // total_stored
    buf.extend_from_slice(&[0u8; 16]); // uuid
    buf.extend_from_slice(&0u32.to_le_bytes()); // landmarks_count
    // alignment padding до 64
    while buf.len() % 64 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&0u32.to_le_bytes()); // varint_data_size = 0

    let man = VarintManifest::deserialize(&buf).unwrap();
    let err = man.to_flat_manifest().unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn f004_zstd_bomb_manifest_is_bounded() {
    use nra_core::manifest::BetaManifest;

    // 128 MiB нулей, сжатых level 19 → ~35 КБ; раньше decode_all разворачивал
    // их целиком (peak RSS 1.14 GiB), теперь лимит обрывает поток рано.
    let zeros = vec![0u8; 128 * 1024 * 1024];
    let bomb = zstd::stream::encode_all(zeros.as_slice(), 19).unwrap();
    assert!(
        bomb.len() < 1024 * 1024,
        "fixture must be small: {}",
        bomb.len()
    );
    let mut data = Vec::new();
    data.extend_from_slice(b"NRA\x02");
    data.extend_from_slice(&bomb);

    let err = BetaManifest::deserialize(&data).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn f013_lz4_prefix_checked_before_allocation() {
    // Заявленный размер 0xFFFFFFFF отклоняется до аллокации
    let mut data = vec![2u8]; // тег LZ4
    data.extend_from_slice(&u32::MAX.to_le_bytes());
    data.extend_from_slice(&[0u8; 64]);

    let err = nra_core::codec::decompress(&data, None).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

// ---------- P0-09: writer не усекает u32 молча ----------

#[test]
fn f009_writer_rejects_oversize_original_size() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f009_oversize.nra");
    let mut writer = nra_core::BetaWriter::new();
    // add_prechunked с original_size > u32::MAX: запись обязана вернуть ошибку
    let recipe = nra_core::dedup::FileRecipe {
        file_id: "huge.bin".to_string(),
        original_size: u32::MAX as u64 + 1,
        chunk_hashes: vec![blake3::hash(b"x").into()],
    };
    let chunk = nra_core::dedup::Chunk {
        hash: blake3::hash(b"x").into(),
        data: b"x".to_vec(),
    };
    writer.add_prechunked(recipe, vec![chunk]).unwrap();
    let err = writer.save(&path).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn f009_writer_rejects_unsafe_file_id() {
    let mut writer = nra_core::BetaWriter::new();
    let err = writer.add_file("../escape.txt", b"evil").unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}

// ---------- P0-07 / F095: дубликаты id при append ----------

#[test]
fn f095_delta_pack_rejects_duplicate_ids() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f095_dup.nra");

    let mut writer = nra_core::BetaWriter::new();
    writer.add_file("a.txt", b"first").unwrap();
    writer.save(&path).unwrap();

    let err =
        nra_core::delta::delta_pack(&path, &[("a.txt", b"second" as &[u8]), ("a.txt", b"third")])
            .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
}

#[test]
fn f095_delta_pack_rejects_id_existing_in_archive() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("f095_existing.nra");

    let mut writer = nra_core::BetaWriter::new();
    writer.add_file("a.txt", b"first").unwrap();
    writer.save(&path).unwrap();

    // Перезапись существующего id без явного replace запрещена
    let err =
        nra_core::delta::delta_pack(&path, &[("a.txt", b"overwritten" as &[u8])]).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);

    // И содержимое архива не изменилось
    let reader = nra_core::beta_reader::BetaReader::open(&path).unwrap();
    assert_eq!(reader.read_file("a.txt").unwrap(), b"first");
}

// ---------- Целостность содержимого: roundtrip валидных архивов ----------

#[test]
fn verify_roundtrip_preserves_content_and_format_v3_v6() {
    let dir = tempfile::tempdir().unwrap();

    // Flat V5 (по умолчанию)
    let p5 = dir.path().join("flat.nra");
    let mut w = nra_core::BetaWriter::new();
    w.add_file("docs/a.txt", b"alpha").unwrap();
    w.add_file("docs/b.txt", b"beta").unwrap();
    w.save(&p5).unwrap();
    let r5 = nra_core::beta_reader::BetaReader::open(&p5).unwrap();
    assert_eq!(r5.read_file("docs/a.txt").unwrap(), b"alpha");

    // Varint V6
    let p6 = dir.path().join("varint.nra");
    let mut w6 = nra_core::BetaWriter::new();
    w6.set_varint_manifest(true);
    w6.add_file("docs/a.txt", b"alpha").unwrap();
    w6.save(&p6).unwrap();
    let r6 = nra_core::beta_reader::BetaReader::open(&p6).unwrap();
    assert_eq!(r6.read_file("docs/a.txt").unwrap(), b"alpha");

    // legacy MsgPack путь: многочанковый файл вынуждает BetaManifest
    let p2 = dir.path().join("legacy.nra");
    let mut w2 = nra_core::BetaWriter::new();
    w2.add_file("big.bin", vec![7u8; 200_000].as_slice())
        .unwrap();
    w2.save(&p2).unwrap();
    let r2 = nra_core::beta_reader::BetaReader::open(&p2).unwrap();
    assert_eq!(r2.read_file("big.bin").unwrap().len(), 200_000);
}

#[test]
fn integrity_check_detects_flipped_payload() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flip.nra");

    let mut w = nra_core::BetaWriter::new();
    w.add_file("payload.bin", vec![0xABu8; 50_000].as_slice())
        .unwrap();
    w.save(&path).unwrap();

    // Флип одного бита точно в сжатом блоке данных: offset берём из манифеста
    // (chunk_table[0].offset), а не из data_section_offset — между ними padding.
    let reader = nra_core::beta_reader::BetaReader::open(&path).unwrap();
    let block_offset = reader.manifest().chunk_table[0].offset as usize;
    drop(reader);
    let mut bytes = std::fs::read(&path).unwrap();
    assert!(block_offset > 32 && block_offset < bytes.len());
    bytes[block_offset] ^= 0x01;
    let corrupt_path = dir.path().join("flip_corrupt.nra");
    std::fs::write(&corrupt_path, &bytes).unwrap();

    let report = nra_core::recovery::check_archive_integrity(&corrupt_path).unwrap();
    assert!(
        !report.corrupted_chunks.is_empty(),
        "одиночный флип должен детектироваться BLAKE3/CRC проверкой"
    );
}

// ---------- zstd-манифест roundtrip остаётся рабочим ----------

#[test]
fn legacy_msgpack_manifest_roundtrip_within_limit() {
    use nra_core::manifest::BetaManifest;
    let m = BetaManifest::new();
    let bytes = m.serialize().unwrap();
    let parsed = BetaManifest::deserialize(&bytes).unwrap();
    assert_eq!(parsed.version, m.version);
}
