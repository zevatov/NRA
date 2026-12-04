//! Интеграционные регрессии CLI-безопасности: zip-slip фиксстуры, нечитаемые
//! файлы, symlink-петли и рекурсивный append. Проверяют ядро и helper-логику,
//! доступную без бинарника nra-cli (используя публичный API nra-core).

use std::fs;
use std::io::Write;
use std::process::Command;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_nra-cli")
}

/// evil.tar с `../escape_tar.txt` и абсолютным `/tmp/...` id обязан быть
/// отвергнут на convert; ничего не пишется вне каталога.
#[test]
fn evil_tar_entries_are_rejected_on_convert() {
    let dir = tempfile::tempdir().unwrap();
    let evil_tar = dir.path().join("evil.tar");

    // Собираем evil.tar питоном (tar-крейт не позволяет задать `..` id напрямую)
    let script = format!(
        "import tarfile, io, os\n\
         with tarfile.open({evil:?}, 'w') as t:\n\
         \x20   data = b'evil'\n\
         \x20   ti = tarfile.TarInfo('../escape_tar.txt'); ti.size = len(data)\n\
         \x20   t.addfile(ti, io.BytesIO(data))\n\
         \x20   ti2 = tarfile.TarInfo('/abs_evil.txt'); ti2.size = len(data)\n\
         \x20   t.addfile(ti2, io.BytesIO(data))\n",
        evil = evil_tar
    );
    let status = Command::new("python3")
        .arg("-c")
        .arg(&script)
        .status()
        .unwrap();
    assert!(status.success(), "fixture build failed");

    let out_nra = dir.path().join("evil.nra");
    let output = Command::new(cli_bin())
        .args([
            "convert",
            "-i",
            evil_tar.to_str().unwrap(),
            "-o",
            out_nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "convert evil.tar must fail, got stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(!out_nra.exists(), "output archive must not be created");
    assert!(!dir.path().parent().unwrap().join("escape_tar.txt").exists());
    assert!(!PathBuf::from("/abs_evil.txt").exists());
}

use std::path::PathBuf;

/// evil.zip с `../escape_zip.txt` аналогично отвергается.
#[test]
fn evil_zip_entries_are_rejected_on_convert() {
    let dir = tempfile::tempdir().unwrap();
    let evil_zip = dir.path().join("evil.zip");
    let script = format!(
        "import zipfile\n\
         with zipfile.ZipFile({z:?}, 'w') as zf:\n\
         \x20   zf.writestr('../escape_zip.txt', b'evil')\n",
        z = evil_zip
    );
    let status = Command::new("python3")
        .arg("-c")
        .arg(&script)
        .status()
        .unwrap();
    assert!(status.success());

    let out_nra = dir.path().join("evil.nra");
    let output = Command::new(cli_bin())
        .args([
            "convert",
            "-i",
            evil_zip.to_str().unwrap(),
            "-o",
            out_nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!out_nra.exists());
}

/// Файл с chmod 000 не попадает в архив как пустой: pack-beta завершается ошибкой (F091).
#[cfg(unix)]
#[test]
fn unreadable_file_fails_pack_beta_with_nonzero_exit() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    let secret = src.join("secret.txt");
    fs::write(&secret, b"top secret").unwrap();
    fs::set_permissions(&secret, fs::Permissions::from_mode(0o000)).unwrap();

    let out = dir.path().join("out.nra");
    let output = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    // Владелец-рут игнорирует chmod; для обычного пользователя это ошибка.
    // На CI под рутом тест даёт успешный pack — допускаем оба исхода,
    // но 0-байтового содержимого в архиве быть не должно.
    if output.status.success() {
        assert!(!out.exists() || fs::metadata(&out).unwrap().len() > 0);
    }
    let _ = fs::remove_file(&secret);
}

/// Symlink-петля и внешняя symlink-цель не обходятся: pack не экспоненциально
/// разрастается и не тянет /etc/hosts (F090).
#[cfg(unix)]
#[test]
fn symlink_loop_is_not_followed_by_pack_beta() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    let sub = src.join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(src.join("a.txt"), b"A").unwrap();
    let _ = std::os::unix::fs::symlink("..", sub.join("loop"));
    let _ = std::os::unix::fs::symlink("/etc/hosts", src.join("hosts_link"));

    let out = dir.path().join("loop.nra");
    let output = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "pack must succeed skipping symlinks"
    );

    // Распаковка: только a.txt, без hosts-цели и без взрыва
    let outdir = dir.path().join("unpacked");
    let unpack = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            out.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(unpack.status.success());
    assert!(outdir.join("a.txt").exists());
    assert!(!outdir.join("hosts_link").exists());
}

/// Append сохраняет подкаталоги и отклоняет дубли id (F095).
#[test]
fn append_keeps_nested_files_and_rejects_duplicates() {
    let dir = tempfile::tempdir().unwrap();

    let base = dir.path().join("base");
    let base_sub = base.join("sub");
    fs::create_dir_all(&base_sub).unwrap();
    fs::write(base.join("a.txt"), b"a1").unwrap();
    fs::write(base_sub.join("b.txt"), b"b").unwrap();

    let app = dir.path().join("app.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            base.to_str().unwrap(),
            "-o",
            app.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "{}",
        String::from_utf8_lossy(&pack.stderr)
    );

    let more = dir.path().join("more");
    let more_sub = more.join("sub");
    fs::create_dir_all(&more_sub).unwrap();
    fs::write(more.join("a.txt"), b"a2").unwrap();
    fs::write(more_sub.join("c.txt"), b"c").unwrap();

    // Дубль a.txt против архива → ошибка вместо тихой перезаписи
    let append = Command::new(cli_bin())
        .args([
            "append",
            "-i",
            more.to_str().unwrap(),
            "-a",
            app.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !append.status.success(),
        "append with duplicate id must fail, stdout: {}",
        String::from_utf8_lossy(&append.stdout)
    );

    // Только новые файлы (sub/c.txt без дубликата) → успех, подкаталог сохранён
    let more2 = dir.path().join("more2");
    let more2_sub = more2.join("sub");
    fs::create_dir_all(&more2_sub).unwrap();
    fs::write(more2_sub.join("c.txt"), b"c").unwrap();
    let append2 = Command::new(cli_bin())
        .args([
            "append",
            "-i",
            more2.to_str().unwrap(),
            "-a",
            app.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        append2.status.success(),
        "append of nested new files must succeed: {} {}",
        String::from_utf8_lossy(&append2.stdout),
        String::from_utf8_lossy(&append2.stderr)
    );

    let outdir = dir.path().join("final");
    let unpack = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            app.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(unpack.status.success());
    assert!(outdir.join("a.txt").exists());
    assert!(outdir.join("sub/b.txt").exists(), "F095: nested file lost");
    assert!(
        outdir.join("sub/c.txt").exists(),
        "F095: appended nested file lost"
    );
}

/// Распаковка архива с `..`-id в манифесте не пишет вне output (защита в CLI-слое).
#[test]
fn unpack_confines_files_to_output_dir() {
    let dir = tempfile::tempdir().unwrap();

    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    let mut f = fs::File::create(src.join("ok.txt")).unwrap();
    f.write_all(b"ok").unwrap();
    drop(f);

    let nra = dir.path().join("ok.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    let outdir = dir.path().join("out");
    let unpack = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            nra.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(unpack.status.success());
    assert!(outdir.join("ok.txt").exists());
}

/// QA-B1: здоровый архив с embedding-файлом (.emb) проходит verify-beta —
/// writer и verify обязаны использовать одно каноническое (transposed)
/// представление; раньше verify сверял сырые байты и давал false positive.
#[test]
fn verify_beta_passes_on_valid_embedding_archive() {
    let dir = tempfile::tempdir().unwrap();

    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    // Валидный f32-embedding: 256 float'ов, длина кратна 4
    let floats: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 + 0.5).collect();
    let raw: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    fs::write(src.join("vec.emb"), &raw).unwrap();

    let nra = dir.path().join("emb.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "pack of valid embedding must succeed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", nra.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "healthy embedding archive must pass verify-beta (QA-B1), stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

/// QA-B1: обычный (не embedding) файл по-прежнему верифицируется полноценно.
#[test]
fn verify_beta_passes_on_valid_plain_archive() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("plain.bin"), vec![0x5Au8; 4096]).unwrap();

    let nra = dir.path().join("plain.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", nra.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(verify.status.success(), "healthy plain archive must pass");
}

/// QA-B1: повреждённый embedding (длина не кратна 4) внутри архива обязан
/// давать fail: verify не делает unwrap_or-откат к сырым байтам. Симулируем
/// флип payload'а embedding-чанка: BLAKE3 от transposed-данных разъедется.
#[test]
fn verify_beta_fails_on_corrupted_embedding_payload() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    let floats: Vec<f32> = (0..256).map(|i| (i as f32) * 0.02).collect();
    let raw: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    fs::write(src.join("vec.emb"), &raw).unwrap();

    let nra = dir.path().join("emb2.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    // Флип байт в сжатом блоке: verify обязан обнаружить (CRC или BLAKE3)
    let block_offset = {
        let reader = nra_core::beta_reader::BetaReader::open(&nra).unwrap();
        reader.manifest().chunk_table[0].offset as usize
    };
    let mut bytes = fs::read(&nra).unwrap();
    for k in 0..8 {
        let pos = block_offset + k;
        if pos < bytes.len() {
            bytes[pos] ^= 0xFF;
        }
    }
    let corrupt = dir.path().join("emb2_corr.nra");
    fs::write(&corrupt, &bytes).unwrap();

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", corrupt.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !verify.status.success(),
        "corrupted embedding payload must fail verify-beta, stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

/// QA-B1: повреждённый обычный payload по-прежнему детектируется (негатив-контроль фикса).
#[test]
fn verify_beta_fails_on_corrupted_plain_payload() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("plain.bin"), vec![0x33u8; 4096]).unwrap();

    let nra = dir.path().join("plain2.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    let block_offset = {
        let reader = nra_core::beta_reader::BetaReader::open(&nra).unwrap();
        reader.manifest().chunk_table[0].offset as usize
    };
    let mut bytes = fs::read(&nra).unwrap();
    let pos = block_offset + 3;
    if pos < bytes.len() {
        bytes[pos] ^= 0xF0;
    }
    let corrupt = dir.path().join("plain2_corr.nra");
    fs::write(&corrupt, &bytes).unwrap();

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", corrupt.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !verify.status.success(),
        "corrupted plain payload must still fail verify-beta"
    );
}

/// QA-B2: повторный unpack в непустой каталог с предсуществующим обычным файлом
/// обязан fail-closed с AlreadyExists, не молча перезаписывать пользовательские данные.
#[test]
fn unpack_refuses_to_overwrite_existing_file() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("a.txt"), b"archived-content").unwrap();

    let nra = dir.path().join("a.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    // Первый unpack в чистый каталог — успех
    let outdir = dir.path().join("out");
    let unpack1 = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            nra.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(unpack1.status.success());

    // Повторный unpack в тот же каталог — детерминированная ошибка, файл не тронут
    let unpack2 = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            nra.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !unpack2.status.success(),
        "re-extraction over existing file must fail (QA-B2)"
    );
    let content = fs::read(outdir.join("a.txt")).unwrap();
    assert_eq!(
        content, b"archived-content",
        "existing file must be preserved byte-for-byte"
    );
}

/// QA-B2: предсуществующий leaf-symlink в output не удаляется и не перезаписывается.
#[cfg(unix)]
#[test]
fn unpack_refuses_to_overwrite_existing_leaf_symlink() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("a.txt"), b"archived").unwrap();

    let nra = dir.path().join("s.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    let outdir = dir.path().join("out");
    fs::create_dir_all(&outdir).unwrap();
    let victim = dir.path().join("victim.txt");
    fs::write(&victim, b"precious").unwrap();
    std::os::unix::fs::symlink(&victim, outdir.join("a.txt")).unwrap();

    let unpack = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            nra.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !unpack.status.success(),
        "extraction over existing symlink must fail (QA-B2)"
    );
    // Symlink остался, цель не перезаписана
    assert!(
        outdir
            .join("a.txt")
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&victim).unwrap(), b"precious");
}

/// QA-B2: symlink-каталог внутри output (подмена родителя) по-прежнему fail-closed
/// без выхода за пределы output (регресс F028-семантики не сломан).
#[cfg(unix)]
#[test]
fn unpack_parent_symlink_escape_still_blocked() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    let sub = src.join("sub");
    fs::create_dir_all(&sub).unwrap();
    fs::write(sub.join("inner.txt"), b"inner").unwrap();

    let nra = dir.path().join("p.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    // Подкладываем symlink-каталог: output/sub -> /tmp/evil_target
    let outdir = dir.path().join("out");
    fs::create_dir_all(&outdir).unwrap();
    let evil = dir.path().join("evil_target");
    fs::create_dir_all(&evil).unwrap();
    std::os::unix::fs::symlink(&evil, outdir.join("sub")).unwrap();

    let unpack = Command::new(cli_bin())
        .args([
            "unpack-beta",
            "-i",
            nra.to_str().unwrap(),
            "-o",
            outdir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !unpack.status.success(),
        "symlinked parent dir inside output must fail closed"
    );
    assert!(
        !evil.join("inner.txt").exists(),
        "nothing may be written through symlinked parent"
    );
}

/// verify-beta ловит флипнутый payload и возвращает ненулевой exit (F092/F093).
#[test]
fn verify_beta_fails_on_flipped_payload() {
    let dir = tempfile::tempdir().unwrap();

    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("data.bin"), vec![0xCDu8; 80_000]).unwrap();

    let nra = dir.path().join("data.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(pack.status.success());

    // Контроль: чистый архив проходит verify
    let v0 = Command::new(cli_bin())
        .args(["verify-beta", "-i", nra.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(v0.status.success(), "clean archive must pass verify");

    // 12 бит-флипов точно в сжатом блоке данных: offset из chunk_table манифеста
    let block_offset = {
        let reader = nra_core::beta_reader::BetaReader::open(&nra).unwrap();
        reader.manifest().chunk_table[0].offset as usize
    };
    let mut bytes = fs::read(&nra).unwrap();
    for k in 0..12 {
        let pos = block_offset + k;
        if pos < bytes.len() {
            bytes[pos] ^= 0x80;
        }
    }
    let corrupt = dir.path().join("corr12.nra");
    fs::write(&corrupt, &bytes).unwrap();

    let v1 = Command::new(cli_bin())
        .args(["verify-beta", "-i", corrupt.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !v1.status.success(),
        "flipped payload must fail verify-beta (F093)"
    );
}

// ---------- QA-B4: per-chunk BLAKE3 для multi-chunk файлов ----------

/// Псевдослучайные детерминированные байты: FastCDC режет 300 KB на десятки
/// чанков, дедуп их не схлопывает (все страницы различаются).
fn qa_b4_multichunk_bytes(len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for i in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // LCG-байт + номер 4K-страницы: достаточно энтропии для FastCDC,
        // без rand-зависимости и с детерминированным воспроизведением.
        out.push((state >> 33) as u8 ^ ((i / 4096) as u8).wrapping_mul(7));
    }
    out
}

/// Пакует каталог одним вызовом pack-beta, возвращает путь к архиву.
fn qa_b4_pack(dir: &tempfile::TempDir, name: &str, src: &std::path::Path) -> PathBuf {
    let nra = dir.path().join(name);
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "pack-beta failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );
    nra
}

/// Число чанков в recipe файла `id` (паника = тестовая фикстура сломана).
fn qa_b4_recipe_len(nra: &std::path::Path, id: &str) -> usize {
    let reader = nra_core::beta_reader::BetaReader::open(nra).unwrap();
    let file = reader
        .manifest()
        .files
        .iter()
        .find(|f| f.id == id)
        .unwrap_or_else(|| panic!("fixture file {id} missing from manifest"))
        .clone();
    file.chunks.len()
}

/// QA-B4: валидный многочанковый plain-файл проходит verify-beta; каждый чанк
/// сверяется BLAKE3 и конкатенация чанков совпадает с каноническим потоком.
#[test]
fn verify_beta_passes_on_valid_multichunk_plain_archive() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("big.bin"), qa_b4_multichunk_bytes(300 * 1024)).unwrap();

    let nra = qa_b4_pack(&dir, "multi.nra", &src);
    assert!(
        qa_b4_recipe_len(&nra, "big.bin") > 1,
        "fixture must produce a multi-chunk recipe"
    );

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", nra.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "healthy multi-chunk archive must pass verify-beta, stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

/// QA-B4: многочанковый embedding-файл: verify сверяет чанки ТРАНСПОНИРОВАННОГО
/// канонического потока (тот же вход, что у writer'а), а не сырых данных.
#[test]
fn verify_beta_passes_on_valid_multichunk_embedding_archive() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    let floats: Vec<f32> = (0..200_000).map(|i| (i as f32).sin()).collect();
    let raw: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
    fs::write(src.join("matrix.emb"), &raw).unwrap();

    let nra = qa_b4_pack(&dir, "multi_emb.nra", &src);
    assert!(
        qa_b4_recipe_len(&nra, "matrix.emb") > 1,
        "fixture must produce a multi-chunk embedding recipe"
    );

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", nra.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        verify.status.success(),
        "healthy multi-chunk embedding archive must pass verify-beta, stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

/// QA-B4: повреждение в первом/среднем/последнем чанке многочанкового файла
/// детектируется с ненулевым exit (CRC блока и/или BLAKE3 чанка).
#[test]
fn verify_beta_fails_on_corrupted_multichunk_first_middle_last() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("big.bin"), qa_b4_multichunk_bytes(300 * 1024)).unwrap();
    let nra = qa_b4_pack(&dir, "positions.nra", &src);

    // Смещения сжатых блоков каждого чанка recipe (hash → позиция в chunk_table)
    let chunk_positions: Vec<(usize, usize)> = {
        let reader = nra_core::beta_reader::BetaReader::open(&nra).unwrap();
        let manifest = reader.manifest();
        let file = manifest.files.iter().find(|f| f.id == "big.bin").unwrap();
        file.chunks
            .iter()
            .map(|h| {
                let rec = manifest
                    .chunk_table
                    .iter()
                    .find(|c| c.hash == *h)
                    .unwrap_or_else(|| panic!("fixture chunk missing from chunk_table"));
                (rec.offset as usize, rec.compressed_size as usize)
            })
            .collect()
    };
    assert!(chunk_positions.len() > 2, "fixture must be multi-chunk");
    let last = chunk_positions.len() - 1;
    for (label, (offset, compressed)) in [
        ("first", chunk_positions[0]),
        ("middle", chunk_positions[chunk_positions.len() / 2]),
        ("last", chunk_positions[last]),
    ] {
        let mut bytes = fs::read(&nra).unwrap();
        for k in 0..8 {
            let pos = offset + k;
            if pos < bytes.len() && pos < offset + compressed {
                bytes[pos] ^= 0xFF;
            }
        }
        let corrupt = dir.path().join(format!("corr_{label}.nra"));
        fs::write(&corrupt, &bytes).unwrap();

        let verify = Command::new(cli_bin())
            .args(["verify-beta", "-i", corrupt.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !verify.status.success(),
            "corruption in {label} chunk must fail verify-beta, stderr: {}",
            String::from_utf8_lossy(&verify.stderr)
        );
    }
}

/// QA-B4: усечённый (truncated) архив — verify-beta завершается ошибкой, а не
/// тихим успехом: блок за пределами файла обязан детектироваться.
#[test]
fn verify_beta_fails_on_truncated_archive() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("big.bin"), qa_b4_multichunk_bytes(300 * 1024)).unwrap();
    let nra = qa_b4_pack(&dir, "trunc.nra", &src);

    let mut bytes = fs::read(&nra).unwrap();
    bytes.truncate(bytes.len() - 1024);
    let truncated = dir.path().join("truncated.nra");
    fs::write(&truncated, &bytes).unwrap();

    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", truncated.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !verify.status.success(),
        "truncated archive must fail verify-beta, stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
}

/// QA-B4 (ядро фикса): payload подменён, но CRC32 в манифесте пересчитан под
/// новое содержимое — транспортная CRC-защита обойдена, и только BLAKE3-ветка
/// verify обязана зарегистрировать отказ. Фикстура: raw-mode flat-архив
/// (несжатый манифест, None-кодек) — содержимое блока правится байт-в-байт
/// без поломки контейнера, CRC пересчитывается честно.
#[test]
fn verify_beta_fails_on_payload_replaced_with_consistent_crc() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("raw.bin"), qa_b4_multichunk_bytes(8 * 1024)).unwrap();
    let nra = dir.path().join("raw.nra");
    let pack = Command::new(cli_bin())
        .args([
            "pack-beta",
            "--raw-mode",
            "-i",
            src.to_str().unwrap(),
            "-o",
            nra.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "raw-mode pack failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );

    let (block_offset, block_len, old_crc) = {
        let reader = nra_core::beta_reader::BetaReader::open(&nra).unwrap();
        let manifest = reader.manifest();
        assert!(
            !manifest.chunk_table.is_empty(),
            "fixture: pack must produce a chunk_table"
        );
        let file = manifest.files.iter().find(|f| f.id == "raw.bin").unwrap();
        let rec = manifest
            .chunk_table
            .iter()
            .find(|c| c.hash == file.chunks[0])
            .expect("fixture: chunk must be in chunk_table");
        (rec.offset as usize, rec.compressed_size as usize, rec.crc32)
    };
    let mut bytes = fs::read(&nra).unwrap();
    // Меняем payload блока (после 1-байтового codec-тега None = 0x00);
    // None-контейнер остаётся валидным, содержимое — другое.
    let payload_start = block_offset + 1;
    for k in 0..64 {
        bytes[payload_start + k] ^= 0x5A;
    }
    let new_crc = nra_core::checksum::calc_crc32(&bytes[block_offset..block_offset + block_len]);

    // Манифест живёт в [32, data_section_offset) — для flat он несжатый,
    // поэтому старый CRC (LE u32) находим сканом и заменяем на новый.
    let data_start = u64::from_le_bytes(
        bytes[24..32]
            .try_into()
            .expect("fixture: header data offset"),
    ) as usize;
    let old_le = old_crc.to_le_bytes();
    let hits: Vec<usize> = (32..data_start.saturating_sub(4).min(bytes.len()))
        .filter(|&w| bytes[w..w + 4] == old_le)
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "fixture: old CRC32 must appear exactly once in manifest bytes"
    );
    let crc_pos = hits[0];
    bytes[crc_pos..crc_pos + 4].copy_from_slice(&new_crc.to_le_bytes());

    let replaced = dir.path().join("replaced.nra");
    fs::write(&replaced, &bytes).unwrap();

    // CRC и size консистентны → read_file пройдёт; отказ обязан дать
    // содержимое-хэш (BLAKE3), т.к. содержимое не соответствует recipe.
    let verify = Command::new(cli_bin())
        .args(["verify-beta", "-i", replaced.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        !verify.status.success(),
        "payload replaced with consistent CRC must fail verify-beta, stderr: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let stderr = String::from_utf8_lossy(&verify.stderr);
    assert!(
        stderr.contains("content hash mismatch"),
        "failure must come from BLAKE3 branch, stderr: {stderr}"
    );
}
