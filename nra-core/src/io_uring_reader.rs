//! io_uring Async Engine for Linux / UNIX fallback.
//! Handles high-performance asynchronous random-access reads.

use std::fs::File;
use std::io;
use crate::async_reader::AsyncRandomAccess;

/// An asynchronous reader that uses `io_uring` on Linux and fallback on other OSes.
#[cfg(target_os = "linux")]
pub struct IoUringReader {
    ring: rio::Rio,
    file: File,
}

#[cfg(target_os = "linux")]
impl IoUringReader {
    /// Open a file for asynchronous io_uring reading.
    ///
    /// # SQPOLL Configuration & Security note (Linux Only):
    /// To unlock sub-microsecond latency, io_uring can be configured to use kernel submission queue polling
    /// (`IORING_SETUP_SQPOLL`). This spawns a kernel thread that continuously polls the submission queue,
    /// avoiding user-to-kernel context switch overhead completely during read submissions.
    ///
    /// However, using SQPOLL comes with strict system requirements:
    /// 1. Prior to Linux 5.10, creating a ring with `IORING_SETUP_SQPOLL` required superuser privileges (`root`
    ///    or the `CAP_SYS_ADMIN` capability). In modern kernels (Linux 5.10+), this is relaxed for security,
    ///    but resource limits (`RLIMIT_MEMLOCK`) still restrict lockable memory allocations.
    /// 2. If running inside Docker/Kubernetes, the container must be run in privileged mode or explicitly granted
    ///    `CAP_SYS_ADMIN` and `CAP_IPC_LOCK` permissions.
    /// 3. Without root/admin privileges, fallback to default non-SQPOLL ring mode (`rio::new()`) is performed.
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        // Default initialization uses non-SQPOLL mode. If SQPOLL is requested and supported (requires root),
        // a custom io_uring setup using raw libc/io-uring crate bindings with IORING_SETUP_SQPOLL flag
        // can be used, falling back to rio::new() on permission errors (EPERM).
        let ring = rio::new()?;
        Ok(Self { ring, file })
    }
}

#[cfg(target_os = "linux")]
impl AsyncRandomAccess for IoUringReader {
    async fn read_at(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; length];
        let completion = self.ring.read_at(&self.file, &mut buf, offset);
        let bytes_read = completion.await?;
        buf.truncate(bytes_read);
        Ok(buf)
    }

    async fn size(&self) -> io::Result<u64> {
        let metadata = self.file.metadata()?;
        Ok(metadata.len())
    }
}

/// Fallback asynchronous reader for non-Linux systems (e.g. macOS).
#[cfg(not(target_os = "linux"))]
pub struct IoUringReader {
    file: File,
}

#[cfg(not(target_os = "linux"))]
impl IoUringReader {
    /// Open a file for fallback asynchronous reading.
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        Ok(Self { file })
    }
}

#[cfg(all(not(target_os = "linux"), not(target_family = "wasm")))]
impl AsyncRandomAccess for IoUringReader {
    async fn read_at(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        let file = self.file.try_clone()?;
        tokio::task::spawn_blocking(move || {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                let mut buf = vec![0u8; length];
                let bytes_read = file.read_at(&mut buf, offset)?;
                buf.truncate(bytes_read);
                Ok(buf)
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut file = file;
                let mut buf = vec![0u8; length];
                file.seek(SeekFrom::Start(offset))?;
                let bytes_read = file.read(&mut buf)?;
                buf.truncate(bytes_read);
                Ok(buf)
            }
        })
        .await
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?
    }

    async fn size(&self) -> io::Result<u64> {
        let metadata = self.file.metadata()?;
        Ok(metadata.len())
    }
}

#[cfg(all(not(target_os = "linux"), target_family = "wasm"))]
impl AsyncRandomAccess for IoUringReader {
    async fn read_at(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = self.file.try_clone()?;
        let mut buf = vec![0u8; length];
        file.seek(SeekFrom::Start(offset))?;
        let bytes_read = file.read(&mut buf)?;
        buf.truncate(bytes_read);
        Ok(buf)
    }

    async fn size(&self) -> io::Result<u64> {
        let metadata = self.file.metadata()?;
        Ok(metadata.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    #[tokio::test]
    async fn test_io_uring_reader_async_read() {
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(b"Hello, io_uring async engine!").unwrap();
        temp.flush().unwrap();

        let reader = IoUringReader::open(temp.path()).unwrap();
        assert_eq!(reader.size().await.unwrap(), 29);

        let res1 = reader.read_at(7, 8).await.unwrap();
        assert_eq!(res1, b"io_uring");

        let res2 = reader.read_at(0, 5).await.unwrap();
        assert_eq!(res2, b"Hello");
    }
}
