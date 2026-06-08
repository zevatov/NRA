// +build ignore

#include <linux/bpf.h>
#include <linux/types.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

char LICENSE[] SEC("license") = "GPL";

struct prefetch_event {
    __u32 fd;
    __u64 offset;
    __u32 length;
};

// Map of active NRA file descriptors monitored by the kernel
struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 256);
    __type(key, __u32);   // File descriptor
    __type(value, __u64); // Size of the archive
} nra_files SEC(".maps");

// Ring buffer to send read events back to NRA user-space prefetch agent
struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 1 << 16); // 64KB
} events SEC(".maps");

SEC("tracepoint/syscalls/sys_enter_pread64")
int trace_pread64(struct trace_event_raw_sys_enter *ctx) {
    __u32 fd = ctx->args[0];
    __u64 offset = ctx->args[2];
    __u32 count = ctx->args[3];

    // Check if this file descriptor is registered as a monitored NRA archive
    __u64 *archive_size = bpf_map_lookup_elem(&nra_files, &fd);
    if (!archive_size) {
        return 0;
    }

    // Submit telemetry event to user-space about current read position.
    // The user-space prefetcher will immediately trigger OS page cache warming
    // based on our Markovian state transition schedules.
    struct prefetch_event *e = bpf_ringbuf_reserve(&events, sizeof(struct prefetch_event), 0);
    if (!e) {
        return 0;
    }

    e->fd = fd;
    e->offset = offset;
    e->length = count;

    bpf_ringbuf_submit(e, 0);
    return 0;
}
