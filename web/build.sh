#!/usr/bin/env bash
# Build the WebAssembly module into web/pkg. Then serve this directory:
#   python3 -m http.server -d web 8000   ->  http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")/.."
cargo build --release --target wasm32-unknown-unknown -p ferro-web
wasm-bindgen --target web --no-typescript --out-dir web/pkg \
  target/wasm32-unknown-unknown/release/ferro_web.wasm
echo "built web/pkg ($(du -h web/pkg/ferro_web_bg.wasm | cut -f1))"
