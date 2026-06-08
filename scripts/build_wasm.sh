#!/bin/bash
# NRA WASM (WASI) Compilation Script
# Builds the nra-core engine for WASI environment (Cloudflare Workers, Edge, Browsers)

set -e

# Navigate to project root
cd "$(dirname "$0")/.."

echo "🦀 Adding wasm32-wasip1 target..."
rustup target add wasm32-wasip1

echo "🛠️ Compiling nra-core for wasm32-wasip1..."
# Disable default features or native linux targets if necessary
# We compile with Rayon single-thread settings for WASM environments if needed,
# but standard cargo build handles target cfg.
cargo build --target wasm32-wasip1 -p nra-core --release

echo "✅ Compilation successful!"
echo "📦 Output binary: target/wasm32-wasip1/release/libnra_core.rlib"
