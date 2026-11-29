#!/usr/bin/env bash
# The truth oracle (core/oracle, its own Cargo package): formatting, clippy (the core's clippy.toml
# applies: no fused multiply-add, no platform transcendental functions), the lexical independence
# check (ci/oracle_check.py, a courtesy pass: it names no core module but the XF schema, and its
# tree holds no GPU crate), the plant runner's own tests (ci/test_oracle_plants.py: a plant that
# does not apply fails the run), the plants' anchors (oracle_plants.py --anchors: each plant's text
# occurs exactly once in its file, read without a build), then, outside CI, ci/oracle_isolated.py:
# the oracle built and tested in a directory git archive fills with the isolated checkout's list
# alone, and five plants reaching for core files that fail to build because the files are absent.
# Beside a full checkout that is not the structural proof (an absolute reach into this checkout
# would build); the proof is the gate core-oracle-isolated, whose job prunes its own checkout to the
# list. Last, the crate's tests run in the normal tree, the test files the contract lets reach the
# core among them. `oracle.sh test` runs the tests alone, in the normal tree.
#
# The crate's tests and the plant runner's own tests run with TMPDIR set to a fresh directory, and
# the run fails when anything is left in it afterwards: a test removes what it makes there, also
# when it fails. The tests are built before TMPDIR is set, so only what they run is checked; they
# run to the end, so every failing test is named. The directory is inspected whether the tests
# pass or fail, and the run exits with the tests' status where it is not 0, else the inspection's.
set -euo pipefail
source "$(dirname "$0")/toolchain.sh"
cd oracle
fresh="$(mktemp -d)"
trap 'rm -rf -- "${fresh:?}"' EXIT
# The first nonzero status of the tests run under the fresh directory, 0 while they all pass.
tests=0
# The directory inspected, what is left reported; then the tests' status where it is not 0, else
# the inspection's.
finish() {
  local left
  left="$(find "$fresh" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')"
  if [ "$left" != 0 ]; then
    echo "oracle: the tests left $left entries in their temporary directory, among them:" >&2
    find "$fresh" -mindepth 1 -maxdepth 1 | sort | head -n 20 >&2 || true
  else
    echo "oracle: the tests left their temporary directory empty"
  fi
  if [ "$tests" != 0 ]; then
    exit "$tests"
  fi
  [ "$left" = 0 ] || exit 1
}
under_fresh() {
  local status=0
  TMPDIR="$fresh" "$@" || status=$?
  if [ "$tests" = 0 ]; then
    tests=$status
  fi
}
if [ "${1:-}" = test ]; then
  cargo test --release --locked --no-run
  under_fresh cargo test --release --locked --no-fail-fast
  finish
  exit
fi
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
python3 ../ci/oracle_check.py
under_fresh python3 ../ci/test_oracle_plants.py
python3 ../ci/oracle_plants.py --anchors
if [ -z "${CI:-}" ]; then
  python3 ../ci/oracle_isolated.py --from-git HEAD
fi
cargo test --release --locked --no-run
under_fresh cargo test --release --locked --no-fail-fast
finish
