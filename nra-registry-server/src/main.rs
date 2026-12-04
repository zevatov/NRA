use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, Path as AxumPath},
    http::StatusCode,
    response::IntoResponse,
    routing::post,
};
use futures_util::StreamExt;
use nra_core::stream_writer::StreamBetaWriter;
use std::fs;
use std::net::SocketAddr;
use tokio_tar::Archive;
use tokio_util::io::StreamReader;
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt};

/// Maximum upload size: 10 GiB (compressed body).
const MAX_UPLOAD_SIZE: usize = 10 * 1024 * 1024 * 1024;
const MAX_ENTRY_DECODED: u64 = 64 * 1024 * 1024;
const MAX_TOTAL_DECODED: u64 = 512 * 1024 * 1024;
const MAX_ENTRIES: usize = 100_000;
const MAX_PATH: usize = 4096;

fn check_entry_budget(declared: u64, total_decoded: u64, count: usize) -> Result<(), &'static str> {
    if declared > MAX_ENTRY_DECODED {
        return Err("entry exceeds 64 MiB");
    }
    if total_decoded.saturating_add(declared) > MAX_TOTAL_DECODED {
        return Err("total decoded size exceeds 512 MiB");
    }
    if count >= MAX_ENTRIES {
        return Err("entry count exceeds 100000");
    }
    Ok(())
}

fn is_windows_drive_absolute(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Sanitize a tar entry path. Rejects traversal, absolute, NUL, backslash, `//`.
pub fn sanitize_entry_path(path: &str) -> Result<String, &'static str> {
    if path.is_empty() {
        return Err("empty path");
    }
    if path.contains('\0') {
        return Err("NUL in path");
    }
    if path.contains('\\') {
        return Err("backslash in path");
    }
    if path.starts_with('/') || is_windows_drive_absolute(path) {
        return Err("absolute path");
    }
    if path.contains("//") {
        return Err("double slash in path");
    }
    if path.len() > MAX_PATH {
        return Err("path exceeds 4096 bytes");
    }
    for segment in path.split('/') {
        if segment == ".." {
            return Err("parent segment");
        }
    }
    Ok(path.to_string())
}

fn reject_non_regular(entry_type: tokio_tar::EntryType) -> Option<&'static str> {
    use tokio_tar::EntryType;
    if entry_type.is_file() {
        return None;
    }
    if entry_type.is_dir() {
        return Some("directory entries are not packed as files");
    }
    if entry_type.is_symlink() {
        return Some("symlink rejected");
    }
    if entry_type.is_hard_link() {
        return Some("hardlink rejected");
    }
    match entry_type {
        EntryType::Regular => None,
        EntryType::Link => Some("hardlink rejected"),
        EntryType::Symlink => Some("symlink rejected"),
        EntryType::Char => Some("character device rejected"),
        EntryType::Block => Some("block device rejected"),
        EntryType::Fifo => Some("fifo rejected"),
        EntryType::Directory => Some("directory entries are not packed as files"),
        _ => Some("non-regular tar entry rejected"),
    }
}

fn cleanup_out_path(out_path: &str) {
    let _ = fs::remove_file(out_path);
}

async fn upload_handler(
    AxumPath(name): AxumPath<String>,
    body: Body,
) -> Result<impl IntoResponse, (StatusCode, String)> {
    tracing::info!("Received upload request for archive: {}", name);
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains("..")
        || name.contains('\0')
    {
        return Err((StatusCode::BAD_REQUEST, "Invalid archive name".into()));
    }

    let stream = body
        .into_data_stream()
        .map(|res| res.map_err(|e| std::io::Error::other(e.to_string())));
    let stream_reader = StreamReader::new(stream);

    let mut archive = Archive::new(stream_reader);
    let mut entries = archive
        .entries()
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let out_path = format!("nra-registry-server/data/{}.nra", name);
    let _ = fs::create_dir_all("nra-registry-server/data");

    let (tx, mut rx) = tokio::sync::mpsc::channel::<(String, Vec<u8>)>(10);
    let writer_out = out_path.clone();

    let writer_task = tokio::task::spawn_blocking(move || -> std::io::Result<()> {
        let file = std::fs::File::create(&writer_out)?;
        let mut writer = StreamBetaWriter::new(file)?;
        while let Some((id, data)) = rx.blocking_recv() {
            writer.add_file(&id, &data)?;
        }
        writer.finalize()?;
        Ok(())
    });

    let fail = |status: StatusCode, msg: String| {
        writer_task.abort();
        cleanup_out_path(&out_path);
        (status, msg)
    };

    let mut count = 0usize;
    let mut total_decoded: u64 = 0;
    while let Some(entry_res) = entries.next().await {
        let mut entry = match entry_res {
            Ok(e) => e,
            Err(e) => return Err(fail(StatusCode::BAD_REQUEST, e.to_string())),
        };
        let header = entry.header();
        let entry_type = header.entry_type();
        if let Some(reason) = reject_non_regular(entry_type) {
            if entry_type.is_dir() {
                continue;
            }
            return Err(fail(StatusCode::BAD_REQUEST, reason.to_string()));
        }
        if !entry_type.is_file() && !matches!(entry_type, tokio_tar::EntryType::Regular) {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                "non-regular tar entry rejected".into(),
            ));
        }

        let path = match entry.path() {
            Ok(p) => p,
            Err(e) => return Err(fail(StatusCode::BAD_REQUEST, e.to_string())),
        };
        let path_str = path.to_string_lossy();
        let sanitized = match sanitize_entry_path(&path_str) {
            Ok(p) => p,
            Err(reason) => {
                return Err(fail(
                    StatusCode::BAD_REQUEST,
                    format!("Invalid entry path: {reason}"),
                ));
            }
        };

        let declared = header.size().unwrap_or(0);
        if let Err(reason) = check_entry_budget(declared, total_decoded, count) {
            return Err(fail(StatusCode::BAD_REQUEST, reason.to_string()));
        }

        use tokio::io::AsyncReadExt;
        let mut limited = (&mut entry).take(MAX_ENTRY_DECODED + 1);
        let mut data = Vec::new();
        if let Err(e) = limited.read_to_end(&mut data).await {
            return Err(fail(StatusCode::BAD_REQUEST, e.to_string()));
        }
        if data.len() as u64 > MAX_ENTRY_DECODED {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("entry exceeds {MAX_ENTRY_DECODED} bytes"),
            ));
        }
        total_decoded = total_decoded.saturating_add(data.len() as u64);
        if total_decoded > MAX_TOTAL_DECODED {
            return Err(fail(
                StatusCode::BAD_REQUEST,
                format!("total decoded size exceeds {MAX_TOTAL_DECODED} bytes"),
            ));
        }

        count += 1;

        if tx.send((sanitized, data)).await.is_err() {
            return Err(fail(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Writer task panicked".to_string(),
            ));
        }
    }

    drop(tx);
    match writer_task.await {
        Ok(Ok(())) => Ok((
            StatusCode::OK,
            format!("Successfully packaged {count} files into {name}.nra"),
        )),
        Ok(Err(e)) => {
            cleanup_out_path(&out_path);
            Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
        }
        Err(e) => {
            cleanup_out_path(&out_path);
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Writer task panicked: {e}"),
            ))
        }
    }
}

#[tokio::main]
async fn main() {
    tracing_subscriber::registry()
        .with(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "nra_registry_server=debug,tower_http=debug".into()),
        )
        .with(tracing_subscriber::fmt::layer())
        .init();

    let serve_dir = ServeDir::new("nra-registry-server/data");

    let app = Router::new()
        .route("/api/v1/upload/:name", post(upload_handler))
        .nest_service("/archives", serve_dir)
        .layer(TraceLayer::new_for_http())
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_SIZE));

    let addr = SocketAddr::from(([127, 0, 0, 1], 3000));
    tracing::info!("NRA Registry Server listening on http://{}", addr);

    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_parent_segment() {
        assert!(sanitize_entry_path("../etc/passwd").is_err());
        assert!(sanitize_entry_path("foo/../bar").is_err());
    }

    #[test]
    fn rejects_absolute_and_backslash_and_nul() {
        assert!(sanitize_entry_path("/etc/passwd").is_err());
        assert!(sanitize_entry_path("C:/windows/system32").is_err());
        assert!(sanitize_entry_path("foo\\bar").is_err());
        assert!(sanitize_entry_path("foo\0bar").is_err());
        assert!(sanitize_entry_path("").is_err());
        assert!(sanitize_entry_path("foo//bar").is_err());
    }

    #[test]
    fn rejects_overlong_path() {
        let long = "a".repeat(MAX_PATH + 1);
        assert!(sanitize_entry_path(&long).is_err());
    }

    #[test]
    fn accepts_normal_relative_path() {
        assert_eq!(
            sanitize_entry_path("images/cat.png").unwrap(),
            "images/cat.png"
        );
        assert_eq!(sanitize_entry_path("a.txt").unwrap(), "a.txt");
    }

    #[test]
    fn reject_non_regular_covers_specials() {
        assert!(reject_non_regular(tokio_tar::EntryType::Symlink).is_some());
        assert!(reject_non_regular(tokio_tar::EntryType::Link).is_some());
        assert!(reject_non_regular(tokio_tar::EntryType::Fifo).is_some());
        assert!(reject_non_regular(tokio_tar::EntryType::Char).is_some());
        assert!(reject_non_regular(tokio_tar::EntryType::Block).is_some());
        assert!(reject_non_regular(tokio_tar::EntryType::Regular).is_none());
    }

    #[test]
    fn rejects_65mib_entry_and_513mib_total_and_over_100k() {
        assert!(check_entry_budget(65 * 1024 * 1024, 0, 0).is_err());
        assert!(check_entry_budget(1, 513 * 1024 * 1024, 0).is_err());
        assert!(check_entry_budget(1, 0, MAX_ENTRIES).is_err());
        assert!(check_entry_budget(64 * 1024 * 1024, 0, 0).is_ok());
        assert!(check_entry_budget(1, 512 * 1024 * 1024 - 1, 99_999).is_ok());
    }
}
