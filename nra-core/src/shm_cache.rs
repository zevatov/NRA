//! Shared Memory Block Cache: Zero-Copy, Cross-Process Block Cache.
//! Uses POSIX Shared Memory and atomic CAS transitions to coordinate
//! decompressions and block sharing between DataLoader workers.

use std::ffi::CString;
use std::io;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const MAGIC: u64 = 0x4E52415F53484D5F; // "NRA_SHM_"
const NUM_SLOTS: usize = 64;
const SLOT_SIZE: usize = 4 * 1024 * 1024; // 4 MB
const HEADERS_TOTAL_SIZE: usize = 8192; // 2 physical memory pages
pub const TOTAL_SHM_SIZE: usize = HEADERS_TOTAL_SIZE + NUM_SLOTS * SLOT_SIZE;

const STATE_EMPTY: u32 = 0;
const STATE_WRITING: u32 = 1;
const STATE_VALID: u32 = 2;

#[repr(C)]
struct SharedHeader {
    magic: u64,
    num_slots: u32,
    slot_size: u32,
    access_counter: AtomicU64,
    _unused: [u8; 40],
}

#[repr(C)]
struct SlotHeader {
    block_offset: AtomicU64,
    state: AtomicU32,
    size: AtomicU32,
    ref_count: AtomicU32,
    _padding: u32,
    write_start_time: AtomicU64,
    last_access: AtomicU64,
    _unused: [u8; 24],
}

/// A cross-process, lock-free block cache implemented in POSIX Shared Memory.
pub struct ShmBlockCache {
    #[allow(dead_code)]
    name: String,
    addr: *mut u8,
}

// Safety: Shared memory pointer is thread-safe as access is coordinated with atomics
unsafe impl Send for ShmBlockCache {}
unsafe impl Sync for ShmBlockCache {}

fn get_monotonic_secs() -> u64 {
    static ANCHOR: OnceLock<Instant> = OnceLock::new();
    let anchor = ANCHOR.get_or_init(Instant::now);
    Instant::now().duration_since(*anchor).as_secs()
}

impl ShmBlockCache {
    /// Open or create a POSIX Shared Memory Cache segment by name.
    ///
    /// The name must start with a slash `/` and contain no other slashes.
    pub fn open(name: &str) -> io::Result<Self> {
        let name_str = if name.starts_with('/') {
            name.to_string()
        } else {
            format!("/{}", name)
        };

        let c_name = CString::new(name_str.as_str()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "Invalid shared memory name")
        })?;

        // 1. Try to open with O_CREAT | O_EXCL to determine if we are the creator
        let mut fd = unsafe {
            libc::shm_open(
                c_name.as_ptr(),
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
                0o666,
            )
        };

        let is_creator = if fd >= 0 {
            true
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                // 2. Already exists, open it in read-write mode
                fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0o666) };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                false
            } else {
                return Err(err);
            }
        };

        // 3. Creator sets the file size
        if is_creator {
            let res = unsafe { libc::ftruncate(fd, TOTAL_SHM_SIZE as libc::off_t) };
            if res < 0 {
                let err = io::Error::last_os_error();
                unsafe { libc::close(fd); libc::shm_unlink(c_name.as_ptr()); }
                return Err(err);
            }
        }

        // 4. Map the memory segment
        let addr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                TOTAL_SHM_SIZE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };

        // Close fd immediately since mapping is active
        unsafe { libc::close(fd); }

        if addr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        let cache = Self {
            name: name_str,
            addr: addr as *mut u8,
        };

        // 5. Initialize or wait for initialization
        if is_creator {
            unsafe {
                let header = &mut *(cache.addr as *mut SharedHeader);
                header.magic = MAGIC;
                header.num_slots = NUM_SLOTS as u32;
                header.slot_size = SLOT_SIZE as u32;
                header.access_counter = AtomicU64::new(1);

                // Zero out slot headers to make sure they are in STATE_EMPTY
                for i in 0..NUM_SLOTS {
                    let slot = cache.slot_header(i);
                    slot.block_offset.store(0, Ordering::Relaxed);
                    slot.state.store(STATE_EMPTY, Ordering::Relaxed);
                    slot.size.store(0, Ordering::Relaxed);
                    slot.ref_count.store(0, Ordering::Relaxed);
                    slot.write_start_time.store(0, Ordering::Relaxed);
                    slot.last_access.store(0, Ordering::Relaxed);
                }
            }
        } else {
            // Wait for creator to finish writing magic
            let start = Instant::now();
            let header = cache.header();
            while header.magic != MAGIC {
                if start.elapsed() > Duration::from_secs(3) {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "Timeout waiting for shared memory cache initialization",
                    ));
                }
                std::thread::yield_now();
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        Ok(cache)
    }

    /// Unlink (destroy) the shared memory segment.
    pub fn unlink(name: &str) -> io::Result<()> {
        let name_str = if name.starts_with('/') {
            name.to_string()
        } else {
            format!("/{}", name)
        };
        let c_name = CString::new(name_str.as_str()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "Invalid name")
        })?;
        let res = unsafe { libc::shm_unlink(c_name.as_ptr()) };
        if res < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn header(&self) -> &SharedHeader {
        unsafe { &*(self.addr as *const SharedHeader) }
    }

    fn slot_header(&self, idx: usize) -> &SlotHeader {
        assert!(idx < NUM_SLOTS);
        unsafe {
            let ptr = self.addr.add(64 + idx * 64) as *const SlotHeader;
            &*ptr
        }
    }

    fn slot_data(&self, idx: usize) -> &[u8] {
        assert!(idx < NUM_SLOTS);
        unsafe {
            let ptr = self.addr.add(HEADERS_TOTAL_SIZE + idx * SLOT_SIZE);
            std::slice::from_raw_parts(ptr, SLOT_SIZE)
        }
    }

    unsafe fn slot_data_mut(&self, idx: usize) -> &mut [u8] {
        unsafe {
            let ptr = self.addr.add(HEADERS_TOTAL_SIZE + idx * SLOT_SIZE);
            std::slice::from_raw_parts_mut(ptr, SLOT_SIZE)
        }
    }

    /// Read a decompressed block from the shared memory cache.
    ///
    /// Copies chunk data out of the slot if found and valid.
    pub fn read_block(&self, block_offset: u64) -> Option<Vec<u8>> {
        for i in 0..NUM_SLOTS {
            let slot = self.slot_header(i);

            if slot.block_offset.load(Ordering::Acquire) == block_offset {
                let mut state = slot.state.load(Ordering::Acquire);
                let start_wait = Instant::now();

                // If currently being written, wait with timeout
                while state == STATE_WRITING {
                    if start_wait.elapsed() > Duration::from_secs(5) {
                        // Reset slot if writing process crashed
                        let _ = slot.state.compare_exchange(
                            STATE_WRITING,
                            STATE_EMPTY,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        return None;
                    }
                    std::thread::yield_now();
                    std::thread::sleep(Duration::from_millis(2));
                    state = slot.state.load(Ordering::Acquire);
                }

                if state == STATE_VALID {
                    // Try to reserve the slot by incrementing reader count
                    slot.ref_count.fetch_add(1, Ordering::SeqCst);

                    // Re-verify after incrementing to prevent race conditions
                    if slot.block_offset.load(Ordering::Acquire) == block_offset
                        && slot.state.load(Ordering::Acquire) == STATE_VALID
                    {
                        let size = slot.size.load(Ordering::Acquire) as usize;
                        let data = self.slot_data(i);
                        let result = data[..size].to_vec();

                        // Update LRU metrics
                        let access = self.header().access_counter.fetch_add(1, Ordering::SeqCst);
                        slot.last_access.store(access, Ordering::Release);

                        slot.ref_count.fetch_sub(1, Ordering::SeqCst);
                        return Some(result);
                    }

                    slot.ref_count.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
        None
    }

    /// Read a specific chunk from a cached block in shared memory.
    ///
    /// This avoids copying the entire 4MB block. It only copies the requested
    /// `length` bytes of the chunk.
    pub fn read_block_chunk(&self, block_offset: u64, inner_offset: usize, length: usize) -> Option<Vec<u8>> {
        for i in 0..NUM_SLOTS {
            let slot = self.slot_header(i);

            if slot.block_offset.load(Ordering::Acquire) == block_offset {
                let mut state = slot.state.load(Ordering::Acquire);
                let start_wait = Instant::now();

                // If currently being written, wait with timeout
                while state == STATE_WRITING {
                    if start_wait.elapsed() > Duration::from_secs(5) {
                        let _ = slot.state.compare_exchange(
                            STATE_WRITING,
                            STATE_EMPTY,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        return None;
                    }
                    std::thread::yield_now();
                    std::thread::sleep(Duration::from_millis(2));
                    state = slot.state.load(Ordering::Acquire);
                }

                if state == STATE_VALID {
                    // Try to reserve the slot by incrementing reader count
                    slot.ref_count.fetch_add(1, Ordering::SeqCst);

                    // Re-verify after incrementing to prevent race conditions
                    if slot.block_offset.load(Ordering::Acquire) == block_offset
                        && slot.state.load(Ordering::Acquire) == STATE_VALID
                    {
                        let size = slot.size.load(Ordering::Acquire) as usize;
                        let end = inner_offset + length;
                        if end <= size {
                            let data = self.slot_data(i);
                            let result = data[inner_offset..end].to_vec();

                            // Update LRU metrics
                            let access = self.header().access_counter.fetch_add(1, Ordering::SeqCst);
                            slot.last_access.store(access, Ordering::Release);

                            slot.ref_count.fetch_sub(1, Ordering::SeqCst);
                            return Some(result);
                        }
                    }

                    slot.ref_count.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
        None
    }

    /// Read a specific chunk from a cached block in shared memory directly into the output slice.
    pub fn read_block_chunk_into(&self, block_offset: u64, inner_offset: usize, length: usize, out: &mut [u8]) -> bool {
        assert!(out.len() >= length);
        for i in 0..NUM_SLOTS {
            let slot = self.slot_header(i);

            if slot.block_offset.load(Ordering::Acquire) == block_offset {
                let mut state = slot.state.load(Ordering::Acquire);
                let start_wait = Instant::now();

                // If currently being written, wait with timeout
                while state == STATE_WRITING {
                    if start_wait.elapsed() > Duration::from_secs(5) {
                        let _ = slot.state.compare_exchange(
                            STATE_WRITING,
                            STATE_EMPTY,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        return false;
                    }
                    std::thread::yield_now();
                    std::thread::sleep(Duration::from_millis(2));
                    state = slot.state.load(Ordering::Acquire);
                }

                if state == STATE_VALID {
                    // Try to reserve the slot by incrementing reader count
                    slot.ref_count.fetch_add(1, Ordering::SeqCst);

                    // Re-verify after incrementing to prevent race conditions
                    if slot.block_offset.load(Ordering::Acquire) == block_offset
                        && slot.state.load(Ordering::Acquire) == STATE_VALID
                    {
                        let size = slot.size.load(Ordering::Acquire) as usize;
                        let end = inner_offset + length;
                        if end <= size {
                            let data = self.slot_data(i);
                            out[..length].copy_from_slice(&data[inner_offset..end]);

                            // Update LRU metrics
                            let access = self.header().access_counter.fetch_add(1, Ordering::SeqCst);
                            slot.last_access.store(access, Ordering::Release);

                            slot.ref_count.fetch_sub(1, Ordering::SeqCst);
                            return true;
                        }
                    }

                    slot.ref_count.fetch_sub(1, Ordering::SeqCst);
                }
            }
        }
        false
    }

    /// Check if the cache contains a valid block at the given offset.
    pub fn contains(&self, block_offset: u64) -> bool {
        for i in 0..NUM_SLOTS {
            let slot = self.slot_header(i);
            if slot.block_offset.load(Ordering::Acquire) == block_offset
                && slot.state.load(Ordering::Acquire) == STATE_VALID
            {
                return true;
            }
        }
        false
    }

    /// Write a decompressed block to the shared memory cache.
    pub fn write_block(&self, block_offset: u64, data: &[u8]) -> bool {
        // 1. Verify it wasn't already written by someone else
        for i in 0..NUM_SLOTS {
            let slot = self.slot_header(i);
            if slot.block_offset.load(Ordering::Acquire) == block_offset
                && slot.state.load(Ordering::Acquire) == STATE_VALID
            {
                return true;
            }
        }

        // 2. Find evictable slot using LRU
        loop {
            let mut best_slot_idx = None;
            let mut min_access = u64::MAX;

            for i in 0..NUM_SLOTS {
                let slot = self.slot_header(i);
                let state = slot.state.load(Ordering::Acquire);
                let ref_count = slot.ref_count.load(Ordering::Acquire);

                if state == STATE_EMPTY {
                    best_slot_idx = Some(i);
                    break;
                }

                if state == STATE_VALID && ref_count == 0 {
                    let last = slot.last_access.load(Ordering::Acquire);
                    if last < min_access {
                        min_access = last;
                        best_slot_idx = Some(i);
                    }
                }
            }

            let Some(idx) = best_slot_idx else {
                // No evictable slots, wait briefly
                std::thread::yield_now();
                std::thread::sleep(Duration::from_millis(2));
                continue;
            };

            let slot = self.slot_header(idx);
            let prev_state = slot.state.load(Ordering::Acquire);

            // Attempt to claim the slot
            if slot.state.compare_exchange(
                prev_state,
                STATE_WRITING,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ).is_ok() {
                // Write slot contents
                unsafe {
                    let slot_buf = self.slot_data_mut(idx);
                    let len = data.len().min(SLOT_SIZE);
                    slot_buf[..len].copy_from_slice(&data[..len]);

                    slot.block_offset.store(block_offset, Ordering::Release);
                    slot.size.store(len as u32, Ordering::Release);
                    slot.ref_count.store(0, Ordering::Release);
                    slot.write_start_time.store(get_monotonic_secs(), Ordering::Release);

                    let access = self.header().access_counter.fetch_add(1, Ordering::SeqCst);
                    slot.last_access.store(access, Ordering::Release);

                    // Mark valid
                    slot.state.store(STATE_VALID, Ordering::Release);
                }
                return true;
            }
        }
    }
}

impl Drop for ShmBlockCache {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.addr as *mut libc::c_void, TOTAL_SHM_SIZE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shm_cache_basic() {
        let name = "nra_test_shm_cache";
        // Clean up before test
        let _ = ShmBlockCache::unlink(name);

        let cache = ShmBlockCache::open(name).unwrap();

        // Write a block
        let data = vec![0x42u8; 1024 * 1024]; // 1 MB
        let offset = 4096u64;
        let success = cache.write_block(offset, &data);
        assert!(success);

        // Read it back
        let read = cache.read_block(offset).unwrap();
        assert_eq!(read, data);

        // Test chunk reading
        let chunk = cache.read_block_chunk(offset, 100, 50).unwrap();
        assert_eq!(chunk, vec![0x42u8; 50]);

        // Clean up
        let _ = ShmBlockCache::unlink(name);
    }
}
