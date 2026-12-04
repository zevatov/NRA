//! High-Performance Vectored/Parallel Random Access Reader.
//! Used for batch sample retrieval and prefetching across multiple offsets.

use std::fs::File;
use std::io;

#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// A structured request for reading a single non-contiguous slice.
pub struct VectoredReadRequest {
    pub offset: u64,
    pub buf: Vec<u8>,
}

/// Perform high-performance parallel random-access reads from a file.
/// Leverages `rayon` to run preads in parallel, avoiding mutex lock contention
/// and unlocking hardware seek concurrency on PCIe NVMe SSDs.
pub fn read_vectored(file: &File, requests: &mut [VectoredReadRequest]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use rayon::prelude::*;
        let res: Result<(), io::Error> = requests
            .par_iter_mut()
            .map(|req| {
                let mut bytes_read = 0;
                while bytes_read < req.buf.len() {
                    let chunk = &mut req.buf[bytes_read..];
                    let n = file.read_at(chunk, req.offset + bytes_read as u64)?;
                    if n == 0 {
                        break;
                    }
                    bytes_read += n;
                }
                Ok(())
            })
            .collect();
        res
    }
    #[cfg(not(unix))]
    {
        // Fallback for non-unix platforms
        use std::io::{Read, Seek, SeekFrom};
        use std::sync::Mutex;
        let file_mutex = Mutex::new(file.try_clone()?);
        for req in requests {
            let mut f = file_mutex.lock().unwrap();
            f.seek(SeekFrom::Start(req.offset))?;
            f.read_exact(&mut req.buf)?;
        }
        Ok(())
    }
}
