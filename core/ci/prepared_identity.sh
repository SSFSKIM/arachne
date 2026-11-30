#!/usr/bin/env bash
# Draws every stream state of the core's tests and the parity kit (examples/under_overlay.rs),
# under the overlay and whole, on one thread and on four, with the core at the commit given and
# at the checkout, and requires byte-identical frames, resolves and refusals: drawing through the
# prepared frame changes no byte the core draws. The base builds with the checkout's example and
# test fixtures (they read only the XF types and the stream's drawing calls), so both sides draw
# the same inputs.
set -euo pipefail
base=${1:?usage: prepared_identity.sh <base commit>}
source "$(dirname "$0")/toolchain.sh"
root=$(git rev-parse --show-toplevel)
work=$(mktemp -d)
git -C "$root" cat-file -e "$base^{commit}" 2>/dev/null ||
  git -C "$root" fetch --quiet --depth 1 origin "$base"
git -C "$root" archive "$base" core | tar -x -C "$work"
cp -R tests/common/. "$work/core/tests/common/"
cp examples/under_overlay.rs "$work/core/examples/"
echo "--- base $base"
(cd "$work/core" && cargo run --release --locked --quiet --example under_overlay -- "$work/base")
echo "--- head $(git rev-parse HEAD)"
cargo run --release --locked --quiet --example under_overlay -- "$work/head"
if diff -rq "$work/base" "$work/head"; then
  echo "prepared-identity: $(ls "$work/head" | wc -l) files byte-identical at the base and at HEAD"
else
  echo "prepared-identity: the base and HEAD draw differently"
  exit 1
fi
