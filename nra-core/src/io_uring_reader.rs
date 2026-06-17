//! io_uring Async Engine for Linux / UNIX fallback.
//! Handles high-performance asynchronous random-access reads.

use std::fs::File;
use std::io;
use crate::async_reader::AsyncRandomAccess;

#[cfg(target_os = "linux")]
use std::os::unix::io::AsRawFd;
#[cfg(target_os = "linux")]
use std::sync::Arc;

#[cfg(all(target_os = "linux", feature = "sqpoll"))]
use io_uring::{opcode, types, IoUring};
#[cfg(all(target_os = "linux", feature = "sqpoll"))]
use std::sync::Mutex;
#[cfg(all(target_os = "linux", feature = "sqpoll"))]
use std::collections::HashMap;
#[cfg(all(target_os = "linux", feature = "sqpoll"))]
use std::sync::atomic::AtomicBool;

/// An asynchronous reader that uses `io_uring` on Linux and fallback on other OSes.
#[cfg(target_os = "linux")]
pub struct IoUringReader {
    #[cfg(feature = "sqpoll")]
    inner: Option<Arc<UringCoordinator>>,
    #[cfg(feature = "sqpoll")]
    fallback_rio: Option<rio::Rio>,
    
    #[cfg(not(feature = "sqpoll"))]
    ring: rio::Rio,
    
    file: File,
}

#[cfg(all(target_os = "linux", feature = "sqpoll"))]
struct UringCoordinator {
    ring: Mutex<IoUring>,
    pending: Mutex<HashMap<u64, std::sync::mpsc::Sender<io::Result<usize>>>>,
    next_id: std::sync::atomic::AtomicU64,
    // Pool of registered buffers
    buffer_pool: Mutex<Vec<usize>>,
    // The actual raw buffers
    buffers: Vec<Vec<u8>>,
    shutdown: AtomicBool,
}

#[cfg(all(target_os = "linux", feature = "sqpoll"))]
impl UringCoordinator {
    fn run_loop(coordinator_weak: std::sync::Weak<Self>) {
        loop {
            let coordinator = match coordinator_weak.upgrade() {
                Some(c) => c,
                None => break,
            };
            
            if coordinator.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            
            let res = {
                let mut ring = coordinator.ring.lock().unwrap();
                ring.submit_and_wait(1)
            };
            if res.is_err() {
                break;
            }
            
            let mut completions = Vec::new();
            {
                let mut ring = coordinator.ring.lock().unwrap();
                let mut cq = ring.completion();
                for cqe in &mut cq {
                    completions.push((cqe.user_data(), cqe.result()));
                }
            }
            
            for (user_data, result) in completions {
                if user_data == u64::MAX {
                    // NOP / Shutdown signal
                    continue;
                }
                let mut pending = coordinator.pending.lock().unwrap();
                if let Some(sender) = pending.remove(&user_data) {
                    let io_res = if result < 0 {
                        Err(io::Error::from_raw_os_error(-result))
                    } else {
                        Ok(result as usize)
                    };
                    let _ = sender.send(io_res);
                }
            }
            
            drop(coordinator);
        }
    }
}

#[cfg(target_os = "linux")]
#[cfg(feature = "sqpoll")]
impl Drop for IoUringReader {
    fn drop(&mut self) {
        if let Some(ref coordinator) = self.inner {
            coordinator.shutdown.store(true, std::sync::atomic::Ordering::Relaxed);
            let nop_op = opcode::Nop::new();
            let mut ring = coordinator.ring.lock().unwrap();
            unsafe {
                let sqe = nop_op.build().user_data(u64::MAX);
                let mut sq = ring.submission();
                while let Err(_) = sq.push(&sqe) {
                    drop(sq);
                    let _ = ring.submitter().submit();
                    sq = ring.submission();
                }
            }
            let _ = ring.submitter().submit();
        }
    }
}

#[cfg(target_os = "linux")]
#[cfg(feature = "sqpoll")]
impl IoUringReader {
    /// Open a file for asynchronous io_uring reading.
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> io::Result<Self> {
        Self::open_with_sqpoll(path, None)
    }

    /// Open with SQPOLL and registered buffers/files.
    pub fn open_with_sqpoll<P: AsRef<std::path::Path>>(path: P, cpu_id: Option<u32>) -> io::Result<Self> {
        let file = File::open(path)?;
        
        let mut builder = io_uring::Builder::new();
        builder.setup_sqpoll(2000);
        if let Some(cpu) = cpu_id {
            builder.setup_sqpoll_cpu(cpu);
        }
        
        match builder.build(256) {
            Ok(mut ring) => {
                let _ = ring.submitter().register_files(&[file.as_raw_fd()]);
                
                let num_buffers = 8;
                let buffer_size = 4 * 1024 * 1024; // 4MB
                let mut buffers = vec![vec![0u8; buffer_size]; num_buffers];
                
                let iovecs: Vec<libc::iovec> = buffers
                    .iter()
                    .map(|buf| libc::iovec {
                        iov_base: buf.as_ptr() as *mut libc::c_void,
                        iov_len: buf.len(),
                    })
                    .collect();
                
                let reg_res = unsafe { ring.submitter().register_buffers(&iovecs) };
                if reg_res.is_ok() {
                    let coordinator = Arc::new(UringCoordinator {
                        ring: Mutex::new(ring),
                        pending: Mutex::new(HashMap::new()),
                        next_id: std::sync::atomic::AtomicU64::new(0),
                        buffer_pool: Mutex::new((0..num_buffers).collect()),
                        buffers,
                        shutdown: AtomicBool::new(false),
                    });
                    
                    let coord_weak = Arc::downgrade(&coordinator);
                    std::thread::spawn(move || {
                        UringCoordinator::run_loop(coord_weak);
                    });
                    
                    return Ok(Self {
                        inner: Some(coordinator),
                        fallback_rio: None,
                        file,
                    });
                }
            }
            Err(_) => {}
        }
        
        // Fallback to standard non-SQPOLL rio
        let ring = rio::new()?;
        Ok(Self {
            inner: None,
            fallback_rio: Some(ring),
            file,
        })
    }
}

#[cfg(target_os = "linux")]
#[cfg(not(feature = "sqpoll"))]
impl IoUringReader {
    /// Open a file for asynchronous io_uring reading.
    pub fn open<P: AsRef<std::path::Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let ring = rio::new()?;
        Ok(Self { ring, file })
    }

    pub fn open_with_sqpoll<P: AsRef<std::path::Path>>(path: P, _cpu_id: Option<u32>) -> io::Result<Self> {
        Self::open(path)
    }
}

#[cfg(target_os = "linux")]
impl IoUringReader {
    /// Synchronous read operation using io_uring.
    pub fn read_at_sync(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        #[cfg(feature = "sqpoll")]
        {
            if let Some(ref coordinator) = self.inner {
                // Try to get a buffer from the registered buffers pool
                let buffer_index = if length <= 4 * 1024 * 1024 {
                    let mut pool = coordinator.buffer_pool.lock().unwrap();
                    pool.pop()
                } else {
                    None
                };
                
                let (tx, rx) = std::sync::mpsc::channel();
                let unique_id = coordinator.next_id.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                
                {
                    let mut pending = coordinator.pending.lock().unwrap();
                    pending.insert(unique_id, tx);
                }
                
                if let Some(buf_idx) = buffer_index {
                    let buf_ptr = coordinator.buffers[buf_idx].as_ptr();
                    let buf_len = length as u32;
                    
                    let read_op = opcode::ReadFixed::new(
                        types::Fd(self.file.as_raw_fd()),
                        buf_ptr,
                        buf_len,
                        buf_idx as u32,
                    )
                    .offset(offset as i64);
                    
                    {
                        let mut ring = coordinator.ring.lock().unwrap();
                        unsafe {
                            let sqe = read_op.build().user_data(unique_id);
                            let mut sq = ring.submission();
                            while let Err(_) = sq.push(&sqe) {
                                drop(sq);
                                let _ = ring.submitter().submit();
                                sq = ring.submission();
                            }
                        }
                        let _ = ring.submitter().submit();
                    }
                    
                    let res = rx.recv().map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
                    
                    // IMPORTANT: Copy data from the registered buffer BEFORE returning
                    // it to the pool. Previously the buffer was returned first, which
                    // allowed another thread to overwrite it before copy_from_slice.
                    let result = match res {
                        Ok(bytes_read) => {
                            let mut output = vec![0u8; bytes_read];
                            output.copy_from_slice(&coordinator.buffers[buf_idx][..bytes_read]);
                            Ok(output)
                        }
                        Err(e) => Err(e),
                    };
                    
                    // Return index to pool only after data has been copied
                    {
                        let mut pool = coordinator.buffer_pool.lock().unwrap();
                        pool.push(buf_idx);
                    }
                    
                    result
                } else {
                    let mut temp_buf = vec![0u8; length];
                    let buf_ptr = temp_buf.as_mut_ptr();
                    let buf_len = length as u32;
                    
                    let read_op = opcode::Read::new(
                        types::Fd(self.file.as_raw_fd()),
                        buf_ptr,
                        buf_len,
                    )
                    .offset(offset as i64);
                    
                    {
                        let mut ring = coordinator.ring.lock().unwrap();
                        unsafe {
                            let sqe = read_op.build().user_data(unique_id);
                            let mut sq = ring.submission();
                            while let Err(_) = sq.push(&sqe) {
                                drop(sq);
                                let _ = ring.submitter().submit();
                                sq = ring.submission();
                            }
                        }
                        let _ = ring.submitter().submit();
                    }
                    
                    let res = rx.recv().map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
                    match res {
                        Ok(bytes_read) => {
                            temp_buf.truncate(bytes_read);
                            Ok(temp_buf)
                        }
                        Err(e) => Err(e),
                    }
                }
            } else if let Some(ref rio) = self.fallback_rio {
                // rio is async, but we can wait synchronously by blocking on the receiver
                // rio::read_at returns a Future we must block on.
                // However, since fallback_rio is only when SQPOLL failed, we can use a blocking fallback.
                let mut buf = vec![0u8; length];
                let file = self.file.try_clone()?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    let bytes_read = file.read_at(&mut buf, offset)?;
                    buf.truncate(bytes_read);
                    Ok(buf)
                }
                #[cfg(not(unix))]
                {
                    use std::io::{Read, Seek, SeekFrom};
                    let mut file = file;
                    file.seek(SeekFrom::Start(offset))?;
                    let bytes_read = file.read(&mut buf)?;
                    buf.truncate(bytes_read);
                    Ok(buf)
                }
            } else {
                Err(io::Error::new(io::ErrorKind::Other, "IoUringReader has no active engine"))
            }
        }
        
        #[cfg(not(feature = "sqpoll"))]
        {
            let mut buf = vec![0u8; length];
            let file = self.file.try_clone()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                let bytes_read = file.read_at(&mut buf, offset)?;
                buf.truncate(bytes_read);
                Ok(buf)
            }
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut file = file;
                file.seek(SeekFrom::Start(offset))?;
                let bytes_read = file.read(&mut buf)?;
                buf.truncate(bytes_read);
                Ok(buf)
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl AsyncRandomAccess for IoUringReader {
    async fn read_at(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        self.read_at_sync(offset, length)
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

    pub fn open_with_sqpoll<P: AsRef<std::path::Path>>(path: P, _cpu_id: Option<u32>) -> io::Result<Self> {
        Self::open(path)
    }

    /// Synchronous fallback read operation.
    pub fn read_at_sync(&self, offset: u64, length: usize) -> io::Result<Vec<u8>> {
        let file = self.file.try_clone()?;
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

    #[tokio::test]
    async fn test_io_uring_reader_sqpoll_read() {
        let mut temp = NamedTempFile::new().unwrap();
        temp.write_all(b"Hello, io_uring SQPOLL engine!").unwrap();
        temp.flush().unwrap();

        let reader = IoUringReader::open_with_sqpoll(temp.path(), None).unwrap();
        assert_eq!(reader.size().await.unwrap(), 30);

        let res1 = reader.read_at(7, 8).await.unwrap();
        assert_eq!(res1, b"io_uring");

        let res2 = reader.read_at(0, 5).await.unwrap();
        assert_eq!(res2, b"Hello");
    }
}
