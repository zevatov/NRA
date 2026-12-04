#![cfg(not(target_family = "wasm"))]

//! Shared Memory Block Cache: Zero-Copy, Cross-Process Block Cache.
//! Uses POSIX Shared Memory and atomic CAS transitions to coordinate
//! decompressions and block sharing between DataLoader workers.

use std::ffi::CString;
use std::io;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MAGIC: u64 = 0x4E52415F53484D5F; // "NRA_SHM_"
const NUM_SLOTS: usize = 64;
const SLOT_SIZE: usize = 4 * 1024 * 1024; // 4 MB
const HEADERS_TOTAL_SIZE: usize = 8192; // 2 physical memory pages

const QUANTUM_NUM_SLOTS: usize = 8;
const QUANTUM_SLOTS_START: usize = HEADERS_TOTAL_SIZE + NUM_SLOTS * SLOT_SIZE;
pub const TOTAL_SHM_SIZE: usize = QUANTUM_SLOTS_START + QUANTUM_NUM_SLOTS * SLOT_SIZE;

const QUANTUM_HEADER_OFFSET: usize =
    std::mem::size_of::<SharedHeader>() + NUM_SLOTS * std::mem::size_of::<SlotHeader>();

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

#[repr(C)]
struct QuantumHeader {
    head: AtomicU32,
    tail: AtomicU32,
    block_offsets: [AtomicU64; 8],
    states: [AtomicU32; 8], // 0: Empty, 1: Writing, 2: Valid
    sizes: [AtomicU32; 8],
    write_start_time: [AtomicU64; 8],
}

#[repr(C)]
struct ActiveJob {
    block_offset: AtomicU64,
    status: AtomicU32, // 0: Empty, 1: Active
    start_time: AtomicU64,
    _padding: u32,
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

/// Parse `NRA_SHM_CACHE`. Unset / `0` / `false` → off (default). `1` / `true` → opt-in.
pub fn parse_shm_env(value: Option<&str>) -> bool {
    match value {
        None => false,
        Some(v) => {
            let v = v.trim();
            v == "1" || v.eq_ignore_ascii_case("true")
        }
    }
}

/// True when the process opted into the POSIX SHM block cache.
pub fn env_opt_in() -> bool {
    parse_shm_env(std::env::var("NRA_SHM_CACHE").ok().as_deref())
}

fn shm_mode_is_private(mode: libc::mode_t) -> bool {
    (mode & 0o077) == 0
}

fn existing_segment_is_safe(fd: libc::c_int) -> io::Result<bool> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let euid = unsafe { libc::geteuid() };
    if st.st_uid != euid {
        return Ok(false);
    }
    Ok(shm_mode_is_private(st.st_mode))
}

impl ShmBlockCache {
    /// Open or create a POSIX Shared Memory Cache segment by name.
    ///
    /// The name must start with a slash `/` and contain no other slashes.
    /// Create mode is `0o600`. Existing segments that are not owned by the
    /// current euid or are group/other-writable are refused (not unlinked).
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
                0o600,
            )
        };

        let is_creator = if fd >= 0 {
            true
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EEXIST) {
                // 2. Already exists, open it in read-write mode. Do not unlink
                // foreign or world/group-writable segments.
                fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0o600) };
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                match existing_segment_is_safe(fd) {
                    Ok(true) => false,
                    Ok(false) => {
                        unsafe { libc::close(fd) };
                        eprintln!(
                            "⚠️ Warning: Refusing to attach shared memory segment {} (foreign owner or group/other-writable). Falling back to process-local cache.",
                            name_str
                        );
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            "Refusing to attach foreign or group/other-writable SHM segment",
                        ));
                    }
                    Err(e) => {
                        unsafe { libc::close(fd) };
                        return Err(e);
                    }
                }
            } else {
                return Err(err);
            }
        };

        // 3. Creator sets the file size
        if is_creator {
            let res = unsafe { libc::ftruncate(fd, TOTAL_SHM_SIZE as libc::off_t) };
            if res < 0 {
                let err = io::Error::last_os_error();
                unsafe {
                    libc::close(fd);
                    libc::shm_unlink(c_name.as_ptr());
                }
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
        unsafe {
            libc::close(fd);
        }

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

                // Zero out quantum header
                let q_hdr = cache.quantum_header();
                q_hdr.head.store(0, Ordering::Relaxed);
                q_hdr.tail.store(0, Ordering::Relaxed);
                for i in 0..8 {
                    q_hdr.block_offsets[i].store(0, Ordering::Relaxed);
                    q_hdr.states[i].store(0, Ordering::Relaxed);
                    q_hdr.sizes[i].store(0, Ordering::Relaxed);
                    q_hdr.write_start_time[i].store(0, Ordering::Relaxed);
                }

                // Zero out active decompression jobs
                let jobs = cache.active_jobs();
                for job in jobs {
                    job.block_offset.store(0, Ordering::Relaxed);
                    job.status.store(0, Ordering::Relaxed);
                    job.start_time.store(0, Ordering::Relaxed);
                }
            }
        } else {
            // Wait for creator to finish writing magic
            let start = Instant::now();
            let header = cache.header();
            loop {
                if header.magic == MAGIC {
                    break;
                }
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

    /// Unlink (destroy) the shared memory segment if it is owned by this euid
    /// and not group/other-writable. Foreign segments are left in place.
    pub fn unlink(name: &str) -> io::Result<()> {
        let name_str = if name.starts_with('/') {
            name.to_string()
        } else {
            format!("/{}", name)
        };
        let c_name = CString::new(name_str.as_str())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "Invalid name"))?;
        let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDONLY, 0o600) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let safe = existing_segment_is_safe(fd);
        unsafe { libc::close(fd) };
        match safe {
            Ok(true) => {}
            Ok(false) => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "Refusing to unlink foreign or group/other-writable SHM segment",
                ));
            }
            Err(e) => return Err(e),
        }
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

    #[allow(clippy::mut_from_ref)]
    unsafe fn slot_data_mut(&self, idx: usize) -> &mut [u8] {
        unsafe {
            let ptr = self.addr.add(HEADERS_TOTAL_SIZE + idx * SLOT_SIZE);
            std::slice::from_raw_parts_mut(ptr, SLOT_SIZE)
        }
    }

    fn quantum_header(&self) -> &QuantumHeader {
        assert_eq!(QUANTUM_HEADER_OFFSET, 4160);
        unsafe {
            let ptr = self.addr.add(QUANTUM_HEADER_OFFSET) as *const QuantumHeader;
            &*ptr
        }
    }

    fn active_jobs(&self) -> &[ActiveJob] {
        assert_eq!(QUANTUM_HEADER_OFFSET, 4160);
        unsafe {
            let ptr = self
                .addr
                .add(QUANTUM_HEADER_OFFSET + std::mem::size_of::<QuantumHeader>())
                as *const ActiveJob;
            std::slice::from_raw_parts(ptr, 64)
        }
    }

    /// Read a decompressed block from the quantum cache.
    pub fn read_quantum(&self, block_offset: u64) -> Option<Vec<u8>> {
        let q_hdr = self.quantum_header();
        for i in 0..8 {
            if q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset {
                let mut state = q_hdr.states[i].load(Ordering::Acquire);
                let start_wait = Instant::now();

                // If currently being written, wait with timeout
                while state == STATE_WRITING {
                    if start_wait.elapsed() > Duration::from_secs(5) {
                        let _ = q_hdr.states[i].compare_exchange(
                            STATE_WRITING,
                            STATE_EMPTY,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        return None;
                    }
                    std::thread::yield_now();
                    std::thread::sleep(Duration::from_millis(2));
                    state = q_hdr.states[i].load(Ordering::Acquire);
                }

                if state == STATE_VALID
                    && q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset
                    && q_hdr.states[i].load(Ordering::Acquire) == STATE_VALID
                {
                    let size = q_hdr.sizes[i].load(Ordering::Acquire) as usize;
                    unsafe {
                        let ptr = self.addr.add(QUANTUM_SLOTS_START + i * SLOT_SIZE);
                        let data = std::slice::from_raw_parts(ptr, size);
                        return Some(data.to_vec());
                    }
                }
            }
        }
        None
    }

    /// Read a specific chunk from a cached block in quantum buffer.
    pub fn read_quantum_chunk(
        &self,
        block_offset: u64,
        inner_offset: usize,
        length: usize,
    ) -> Option<Vec<u8>> {
        let q_hdr = self.quantum_header();
        for i in 0..8 {
            if q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset {
                let mut state = q_hdr.states[i].load(Ordering::Acquire);
                let start_wait = Instant::now();

                while state == STATE_WRITING {
                    if start_wait.elapsed() > Duration::from_secs(5) {
                        let _ = q_hdr.states[i].compare_exchange(
                            STATE_WRITING,
                            STATE_EMPTY,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        return None;
                    }
                    std::thread::yield_now();
                    std::thread::sleep(Duration::from_millis(2));
                    state = q_hdr.states[i].load(Ordering::Acquire);
                }

                if state == STATE_VALID
                    && q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset
                    && q_hdr.states[i].load(Ordering::Acquire) == STATE_VALID
                {
                    let size = q_hdr.sizes[i].load(Ordering::Acquire) as usize;
                    let end = inner_offset + length;
                    if end <= size {
                        unsafe {
                            let ptr = self
                                .addr
                                .add(QUANTUM_SLOTS_START + i * SLOT_SIZE + inner_offset);
                            let data = std::slice::from_raw_parts(ptr, length);
                            return Some(data.to_vec());
                        }
                    }
                }
            }
        }
        None
    }

    /// Read a specific chunk from a cached block in quantum buffer directly into the output slice.
    pub fn read_quantum_chunk_into(
        &self,
        block_offset: u64,
        inner_offset: usize,
        length: usize,
        out: &mut [u8],
    ) -> bool {
        assert!(out.len() >= length);
        let q_hdr = self.quantum_header();
        for i in 0..8 {
            if q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset {
                let mut state = q_hdr.states[i].load(Ordering::Acquire);
                let start_wait = Instant::now();

                while state == STATE_WRITING {
                    if start_wait.elapsed() > Duration::from_secs(5) {
                        let _ = q_hdr.states[i].compare_exchange(
                            STATE_WRITING,
                            STATE_EMPTY,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        );
                        return false;
                    }
                    std::thread::yield_now();
                    std::thread::sleep(Duration::from_millis(2));
                    state = q_hdr.states[i].load(Ordering::Acquire);
                }

                if state == STATE_VALID
                    && q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset
                    && q_hdr.states[i].load(Ordering::Acquire) == STATE_VALID
                {
                    let size = q_hdr.sizes[i].load(Ordering::Acquire) as usize;
                    let end = inner_offset + length;
                    if end <= size {
                        unsafe {
                            let ptr = self
                                .addr
                                .add(QUANTUM_SLOTS_START + i * SLOT_SIZE + inner_offset);
                            out[..length].copy_from_slice(std::slice::from_raw_parts(ptr, length));
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    /// Write a decompressed block to the quantum cache.
    pub fn write_quantum(&self, block_offset: u64, data: &[u8]) -> bool {
        if data.len() > SLOT_SIZE {
            // Block exceeds SLOT_SIZE limit; do not write to SHM to prevent truncation corruption.
            return false;
        }
        let q_hdr = self.quantum_header();

        // 1. Verify it wasn't already written by someone else in the quantum cache
        for i in 0..8 {
            if q_hdr.block_offsets[i].load(Ordering::Acquire) == block_offset
                && q_hdr.states[i].load(Ordering::Acquire) == STATE_VALID
            {
                return true;
            }
        }

        // 2. FIFO allocation: advance tail atomically
        let idx = (q_hdr.tail.fetch_add(1, Ordering::SeqCst) % 8) as usize;

        // Try to transition state to WRITING
        let prev_state = q_hdr.states[idx].load(Ordering::Acquire);
        if q_hdr.states[idx]
            .compare_exchange(
                prev_state,
                STATE_WRITING,
                Ordering::SeqCst,
                Ordering::SeqCst,
            )
            .is_ok()
        {
            unsafe {
                let ptr = self.addr.add(QUANTUM_SLOTS_START + idx * SLOT_SIZE);
                let dest = std::slice::from_raw_parts_mut(ptr, SLOT_SIZE);
                let len = data.len().min(SLOT_SIZE);
                dest[..len].copy_from_slice(&data[..len]);

                q_hdr.block_offsets[idx].store(block_offset, Ordering::Release);
                q_hdr.sizes[idx].store(len as u32, Ordering::Release);
                q_hdr.write_start_time[idx].store(get_monotonic_secs(), Ordering::Release);
                q_hdr.states[idx].store(STATE_VALID, Ordering::Release);
            }
            return true;
        }
        false
    }

    /// Register an active decompression job.
    /// Returns `true` if this process successfully claimed the job,
    /// or `false` if another worker is already decompressing it.
    pub fn try_register_decompression_job(&self, block_offset: u64) -> bool {
        let jobs = self.active_jobs();

        // First check if a job for this block is already active
        for job in jobs.iter().take(64) {
            if job.block_offset.load(Ordering::Acquire) == block_offset {
                let status = job.status.load(Ordering::Acquire);
                if status == 1 {
                    // Check for timeout (e.g., 5 seconds)
                    let start = job.start_time.load(Ordering::Acquire);
                    let now = get_monotonic_secs();
                    if now >= start && now - start > 5 {
                        // Reset/hijack: Try to update start time to now
                        if job
                            .start_time
                            .compare_exchange(start, now, Ordering::SeqCst, Ordering::SeqCst)
                            .is_ok()
                        {
                            return true; // We hijacked it!
                        }
                    }
                    return false; // Another worker is actively decompressing it
                }
            }
        }

        // Find an empty slot and claim it
        loop {
            let mut empty_idx = None;
            for (i, job) in jobs.iter().enumerate().take(64) {
                if job.status.load(Ordering::Acquire) == 0 {
                    empty_idx = Some(i);
                    break;
                }
            }

            let Some(idx) = empty_idx else {
                // No empty slots, wait and try again
                std::thread::yield_now();
                continue;
            };

            let job = &jobs[idx];
            if job
                .status
                .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                job.block_offset.store(block_offset, Ordering::Release);
                job.start_time
                    .store(get_monotonic_secs(), Ordering::Release);
                return true; // Claimed successfully!
            }
        }
    }

    /// Complete an active decompression job.
    pub fn finish_decompression_job(&self, block_offset: u64) {
        let jobs = self.active_jobs();
        for job in jobs.iter().take(64) {
            if job.block_offset.load(Ordering::Acquire) == block_offset
                && job.status.load(Ordering::Acquire) == 1
            {
                job.status.store(0, Ordering::Release);
                break;
            }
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
    pub fn read_block_chunk(
        &self,
        block_offset: u64,
        inner_offset: usize,
        length: usize,
    ) -> Option<Vec<u8>> {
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
                            let access =
                                self.header().access_counter.fetch_add(1, Ordering::SeqCst);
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
    pub fn read_block_chunk_into(
        &self,
        block_offset: u64,
        inner_offset: usize,
        length: usize,
        out: &mut [u8],
    ) -> bool {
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
                            let access =
                                self.header().access_counter.fetch_add(1, Ordering::SeqCst);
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
        if data.len() > SLOT_SIZE {
            // Block exceeds SLOT_SIZE limit; do not write to SHM to prevent truncation corruption.
            return false;
        }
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
            if slot
                .state
                .compare_exchange(
                    prev_state,
                    STATE_WRITING,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                // Write slot contents
                unsafe {
                    let slot_buf = self.slot_data_mut(idx);
                    let len = data.len().min(SLOT_SIZE);
                    slot_buf[..len].copy_from_slice(&data[..len]);

                    slot.block_offset.store(block_offset, Ordering::Release);
                    slot.size.store(len as u32, Ordering::Release);
                    slot.ref_count.store(0, Ordering::Release);
                    slot.write_start_time
                        .store(get_monotonic_secs(), Ordering::Release);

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
    fn shm_env_default_is_off() {
        assert!(!parse_shm_env(None));
        assert!(!parse_shm_env(Some("")));
        assert!(!parse_shm_env(Some("0")));
        assert!(!parse_shm_env(Some("false")));
        assert!(!parse_shm_env(Some("FALSE")));
        assert!(parse_shm_env(Some("1")));
        assert!(parse_shm_env(Some("true")));
        assert!(parse_shm_env(Some("TRUE")));
    }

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

    #[test]
    fn shm_create_mode_is_owner_only() {
        let name = "nra_test_shm_mode_0600";
        let _ = ShmBlockCache::unlink(name);
        let _cache = ShmBlockCache::open(name).unwrap();

        let name_str = format!("/{name}");
        let c_name = CString::new(name_str).unwrap();
        let fd = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDONLY, 0o600) };
        assert!(fd >= 0);
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::fstat(fd, &mut st) }, 0);
        unsafe { libc::close(fd) };
        let mode = st.st_mode & 0o777;
        assert_eq!(mode, 0o600, "SHM create mode must be 0o600, got {mode:#o}");
        assert_eq!(mode & 0o077, 0);

        let _ = ShmBlockCache::unlink(name);
    }

    #[test]
    fn test_quantum_superposition_buffer() {
        let name = "nra_test_quantum_cache";
        let _ = ShmBlockCache::unlink(name);

        let cache = ShmBlockCache::open(name).unwrap();

        // 1. Write quantum block
        let data = vec![0x99u8; 512 * 1024]; // 512 KB
        let offset = 8192u64;
        let success = cache.write_quantum(offset, &data);
        assert!(success);

        // 2. Read it back
        let read = cache.read_quantum(offset).unwrap();
        assert_eq!(read, data);

        // 3. Read chunk
        let chunk = cache.read_quantum_chunk(offset, 10, 20).unwrap();
        assert_eq!(chunk, vec![0x99u8; 20]);

        // 4. Read chunk into
        let mut out = vec![0u8; 20];
        let ok = cache.read_quantum_chunk_into(offset, 10, 20, &mut out);
        assert!(ok);
        assert_eq!(out, vec![0x99u8; 20]);

        let _ = ShmBlockCache::unlink(name);
    }

    #[test]
    fn test_mycelium_coordination() {
        let name = "nra_test_mycelium";
        let _ = ShmBlockCache::unlink(name);

        let cache = ShmBlockCache::open(name).unwrap();

        let block_offset = 12345u64;

        // 1. First worker tries to claim decompression job: succeeds
        let first_claim = cache.try_register_decompression_job(block_offset);
        assert!(first_claim);

        // 2. Second worker tries to claim decompression job: fails (already running)
        let second_claim = cache.try_register_decompression_job(block_offset);
        assert!(!second_claim);

        // 3. First worker finishes decompression job
        cache.finish_decompression_job(block_offset);

        // 4. Job can now be claimed again or status is idle
        let third_claim = cache.try_register_decompression_job(block_offset);
        assert!(third_claim);

        cache.finish_decompression_job(block_offset);
        let _ = ShmBlockCache::unlink(name);
    }
}
