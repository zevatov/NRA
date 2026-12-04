use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let has_ebpf = env::var("CARGO_FEATURE_EBPF").is_ok();

    if target_os == "linux" && has_ebpf {
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
        let status = Command::new("clang")
            .args([
                "-O2",
                "-target",
                "bpf",
                "-c",
                "src/nra_prefetch.bpf.c",
                "-o",
                out_dir.join("nra_prefetch.bpf.o").to_str().unwrap(),
            ])
            .status();

        match status {
            Ok(s) if s.success() => {
                println!("cargo:rerun-if-changed=src/nra_prefetch.bpf.c");
            }
            _ => {
                panic!(
                    "Failed to compile eBPF program 'src/nra_prefetch.bpf.c'. Make sure clang and libbpf development headers are installed."
                );
            }
        }
    }
}
