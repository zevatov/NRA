# Contributing to NRA

Thank you for your interest in contributing to NRA! 🧬

## Getting Started

### Prerequisites

- **Rust stable** (workspace `edition = "2024"`; no MSRV pin) — [Install Rust](https://rustup.rs/)
- **Python 3.10** — tested version for the Python SDK (matrix CI); `requires-python >= 3.8` is not a tested claim
- **libfuse-dev** (Linux) or **macFUSE** (macOS) — optional, for FUSE mount support (not part of default CI gates)

### Building from Source

Same commands as [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
git clone https://github.com/zevatov/NRA.git
cd NRA

# Formatting & lint (as CI)
cargo fmt --all -- --check
cargo clippy --workspace --exclude nra-python --all-targets -- -D warnings

# Run tests (as CI)
cargo test --workspace --exclude nra-python --all-targets

# Build the CLI
cargo build --release -p nra-cli
```

### Building the Python SDK

As the `python_wheel` CI job (local wheel, not PyPI):

```bash
python3 -m pip install maturin pytest
maturin build --release -m nra-python/Cargo.toml -i python3.10
python3 -m pip install nra-python/dist/*.whl   # local wheel, not PyPI
python3 -c "import nra"
python3 -m pytest -q nra-python/tests
```

## Project Structure

```
NRA/
├── nra-core/          # Core library: compression, dedup, manifest, crypto
├── nra-cli/           # CLI tool: pack, extract, convert, stream, mount
├── nra-python/        # Python SDK (PyO3 bindings)
├── nra-registry/      # HTTP streaming client for cloud archives
├── nra-registry-server/ # Registry server (Axum)
├── nra-tensor/        # Tensor/SafeTensors integration
├── bench_tool/        # Benchmarking tools
├── docs/              # Whitepapers, reports, asset images
└── examples/          # Example scripts
```

## How to Contribute

### Bug Reports & Feature Requests

Use [GitHub Issues](https://github.com/zevatov/NRA/issues) with our templates.

### Code Contributions

1. **Fork** the repository
2. Create a **feature branch** (`git checkout -b feat/my-feature`)
3. Make your changes
4. Run tests: `cargo test --workspace --exclude nra-python --all-targets`
5. Submit a **Pull Request**

### Areas We Need Help With

- 🐧 **Linux/Windows testing** — We develop primarily on macOS
- 📊 **Benchmarks** — More datasets, more comparisons
- 🌍 **Documentation** — English translations, tutorials
- 🔌 **Integrations** — TensorFlow, JAX, HuggingFace `datasets` library

## Code Style

- Rust: Follow `rustfmt` defaults (`cargo fmt`)
- Python: Follow PEP 8
- Commits: Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`)

## License

By contributing, you agree that your contributions will be licensed under the **MIT License**.
