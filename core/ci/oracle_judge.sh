#!/usr/bin/env bash
# The judging program (core/oracle-judge, its own Cargo package beside the oracle): formatting,
# clippy (the core's clippy.toml applies), then its tests. It shares the oracle's judge
# (core/oracle/tests/common/judge.rs) by path, so a change there is built and tested here too.
#
# The tests run with TMPDIR set to a fresh directory, and the run fails when anything is left in it
# afterwards, also when a test fails. The tests are built before TMPDIR is set, so only what they
# run is checked; they run to the end, so every failing test is named.
set -euo pipefail
source "$(dirname "$0")/toolchain.sh"
cd oracle-judge
fresh="$(mktemp -d)"
trap 'rm -rf -- "${fresh:?}"' EXIT
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked --no-run
status=0
TMPDIR="$fresh" cargo test --release --locked --no-fail-fast || status=$?
left="$(find "$fresh" -mindepth 1 -maxdepth 1 | wc -l | tr -d ' ')"
if [ "$left" != 0 ]; then
  echo "oracle-judge: the tests left $left entries in their temporary directory, among them:" >&2
  find "$fresh" -mindepth 1 -maxdepth 1 | sort | head -n 20 >&2 || true
  exit 1
fi
echo "oracle-judge: the tests left their temporary directory empty"
exit "$status"
