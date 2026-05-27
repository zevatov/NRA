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
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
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

#[cfg(not(target_os = "linux"))]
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
