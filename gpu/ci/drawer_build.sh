#!/usr/bin/env bash
# The drawer's measurement branch, which never merges: the GPU crate, taking the core by path,
# built with the core, and their Rust tests run on lavapipe (the GPU crate's whole suite, the
# core's prepared-frame tests; core-test runs the core's whole suite). The GPU crate's lock gains
# the core here, so nothing builds `--locked`; the lock's change is printed for a later commit to
# take. Built for iteration: no LTO and many codegen units (the core's bytes do not depend on
# either; timings are taken elsewhere).
set -euo pipefail
bash "$(dirname "$0")/software_vulkan.sh"
source "$(dirname "$0")/toolchain.sh"
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_INCREMENTAL=0
export ARACHNE_GPU_TEST_MODE=software
echo "--- the GPU crate (gpu/)"
cargo test --release -- --nocapture
echo "--- the GPU crate's lock, as this build left it"
git --no-pager diff --stat -- Cargo.lock
git --no-pager diff -- Cargo.lock
echo "--- the core's prepared frame (core/)"
cd ../core
cargo test --release --test prepared
