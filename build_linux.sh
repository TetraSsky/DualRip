#!/usr/bin/env bash
set -e
pip install -r requirements.txt pyinstaller
python tools/build_core.py
pyinstaller dualrip_linux.spec --noconfirm
cargo build --release -p dualrip-cli --manifest-path rust/Cargo.toml
cp rust/target/release/DualRip-cli dist/DualRip-cli
echo
echo "Build done: dist/DualRip and dist/DualRip-cli"
