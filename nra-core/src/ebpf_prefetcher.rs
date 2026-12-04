//! eBPF Kernel-Level Prefetcher loader and manager (Linux Only, macOS Fallback).

use std::io;

#[cfg(all(target_os = "linux", feature = "ebpf"))]
pub struct EbpfPrefetcher {
    skel: Option<libbpf_rs::Object>,
    ringbuf: Option<libbpf_rs::RingBuffer>,
}

#[cfg(all(target_os = "linux", feature = "ebpf"))]
impl EbpfPrefetcher {
    pub fn new() -> Self {
        println!("🦀 [eBPF Prefetcher] Initializing kernel-level prefetch manager...");
        Self {
            skel: None,
            ringbuf: None,
        }
    }

    pub fn register_archive(&mut self, fd: i32, size: u64) -> io::Result<()> {
        println!(
            "🦀 [eBPF Prefetcher] Registering archive FD {} (size: {} bytes)",
            fd, size
        );
        if let Some(ref mut obj) = self.skel {
            if let Some(mut maps) = obj.maps_mut() {
                if let Some(mut nra_files) = maps.find_map_mut("nra_files") {
                    let fd_bytes = fd.to_ne_bytes();
                    let size_bytes = size.to_ne_bytes();
                    nra_files
                        .update(&fd_bytes, &size_bytes, libbpf_rs::MapFlags::ANY)
                        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
                }
            }
        }
        Ok(())
    }

    pub fn start_polling<F>(&mut self, mut callback: F) -> io::Result<()>
    where
        F: FnMut(i32, u64, u32) + Send + 'static,
    {
        // Load the eBPF object
        let bpf_bytes = include_bytes!(concat!(env!("OUT_DIR"), "/nra_prefetch.bpf.o"));
        let mut open_obj = libbpf_rs::ObjectBuilder::default()
            .open_memory("nra_prefetch.bpf.o", bpf_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

        let mut load_obj = open_obj
            .load()
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;

        // Attach tracepoint programs
        if let Some(mut progs) = load_obj.programs_mut() {
            if let Some(mut prog) = progs.find_program_mut("trace_pread64") {
                prog.attach()
                    .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            }
        }

        // Setup Ring Buffer to listen to read events from the kernel
        let mut builder = libbpf_rs::RingBufferBuilder::new();
        if let Some(ref maps) = load_obj.maps() {
            if let Some(events_map) = maps.find_map("events") {
                builder
                    .add(events_map, move |data| {
                        if data.len() >= 16 {
                            let fd = i32::from_ne_bytes(data[0..4].try_into().unwrap());
                            let offset = u64::from_ne_bytes(data[4..12].try_into().unwrap());
                            let length = u32::from_ne_bytes(data[12..16].try_into().unwrap());
                            callback(fd, offset, length);
                        }
                        0
                    })
                    .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            }
        }

        self.ringbuf = Some(
            builder
                .build()
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?,
        );
        self.skel = Some(load_obj);

        // Spawn poll thread
        if let Some(rb) = self.ringbuf.take() {
            std::thread::spawn(move || {
                loop {
                    if let Err(e) = rb.poll(std::time::Duration::from_millis(100)) {
                        eprintln!("🦀 [eBPF Prefetcher] Ringbuf poll error: {:?}", e);
                        break;
                    }
                }
            });
        }

        Ok(())
    }
}

#[cfg(not(all(target_os = "linux", feature = "ebpf")))]
pub struct EbpfPrefetcher;

#[cfg(not(all(target_os = "linux", feature = "ebpf")))]
impl Default for EbpfPrefetcher {
    fn default() -> Self {
        Self::new()
    }
}

impl EbpfPrefetcher {
    pub fn new() -> Self {
        Self
    }

    pub fn register_archive(&self, _fd: i32, _size: u64) -> io::Result<()> {
        // No-op fallback for non-Linux or disabled ebpf
        Ok(())
    }

    pub fn start_polling<F>(&self, _callback: F) -> io::Result<()>
    where
        F: FnMut(i32, u64, u32) + Send + 'static,
    {
        // No-op fallback
        Ok(())
    }
}
