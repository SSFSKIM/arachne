#!/usr/bin/env bash
# The drawer's measurement branch, which never merges: the GPU crate, taking the core by path,
# built with the core, and its Rust tests run on lavapipe (core-test runs the core's own suite,
# its prepared-frame tests among them). The GPU crate's lock holds the core, so the build is
# `--locked`. Built for iteration: no LTO and many codegen units (the core's bytes do not depend on
# either; timings are taken elsewhere).
set -euo pipefail
bash "$(dirname "$0")/software_vulkan.sh"
source "$(dirname "$0")/toolchain.sh"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_INCREMENTAL=0
export ARACHNE_GPU_TEST_MODE=software
echo "--- the measurement's A/B pairing (gpu/ci/measure_ab.py)"
python3 ci/test_measure_ab.py
echo "--- the GPU crate (gpu/)"
cargo test --release --locked --no-fail-fast -- --nocapture
echo "--- the Python feature builds (the binding's matches over the crate's errors)"
cargo build --release --locked --features python --lib
echo "--- the GPU crate's lock, as this build left it"
git --no-pager diff --stat -- Cargo.lock
git --no-pager diff -- Cargo.lock
