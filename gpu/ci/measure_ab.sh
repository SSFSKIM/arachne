#!/usr/bin/env bash
# One measurement drawn by two revisions of the drawer on one runner, in alternation, so that a
# difference between them is measured on one host rather than across two jobs. It builds the
# measuring tool (gpu/examples/drawer_measure.rs) at the base revision given and at the checkout,
# each as the crate's release profile builds it, generates the official streams it is asked for
# once (gpu/ci/official_streams.sh), and runs base, head, base, head on the software adapter,
# each run its own process (its own pipelines) with the comparison after each case. It prints
# gpu/ci/measure_ab.py's pairing of the four runs (ab.md, ab.json) between markers.
#
#     bash gpu/ci/measure_ab.sh <part> <base commit> <scenes> [<drawer_measure arguments>...]
set -euo pipefail
part=$1
base=$2
scenes=$3
shift 3
root=$(cd "$(dirname "$0")/../.." && pwd)
out="${RUNNER_TEMP:-/tmp}/measure-$part"
mkdir -p "$out"
export MESA_SHADER_CACHE_MAX_SIZE=8G
start=$(date +%s)
bash "$root/gpu/ci/software_vulkan.sh"
command -v uv >/dev/null || pipx install uv==0.12.3
timeout 600 sudo -n apt-get -o Acquire::Retries=3 install -y -qq --no-install-recommends \
  libcairo2-dev libpango1.0-dev pkg-config
echo "--- the runner"
nproc
dpkg-query -W libvulkan1 mesa-vulkan-drivers
echo "--- the official streams"
bash "$root/gpu/ci/official_streams.sh" "$out/streams" "$scenes"
official=()
for name in ${scenes//,/ }; do
  official+=(--official "$name=$out/streams/$name.xf")
done
echo "--- the measuring tool at the checkout, $(git -C "$root" rev-parse HEAD)"
(
  source "$root/gpu/ci/toolchain.sh"
  cargo build --release --locked --features bench --example drawer_measure
)
head_tool=$root/gpu/target/release/examples/drawer_measure
echo "--- the measuring tool at the base, $base"
git -C "$root" cat-file -e "$base^{commit}" 2>/dev/null ||
  git -C "$root" fetch --quiet --no-tags --depth 1 origin "$base"
git -C "$root" worktree add --quiet --detach "$out/base-src" "$base"
(
  source "$out/base-src/gpu/ci/toolchain.sh"
  cargo build --release --locked --features bench --example drawer_measure
)
base_tool=$out/base-src/gpu/target/release/examples/drawer_measure
uv venv --quiet --python 3.12 "$out/compare-env"
uv pip install --quiet --python "$out/compare-env/bin/python" numpy scipy "$root/compare"
python=$out/compare-env/bin/python
status=0
for round in 1 2; do
  for side in base head; do
    tool=$base_tool
    [ "$side" = head ] && tool=$head_tool
    dir="$out/$side-$round"
    mkdir -p "$dir"
    echo "--- $side, round $round, $(( $(date +%s) - start ))s in"
    "$tool" --door software --out "$dir" --compare "$python $root/gpu/ci/measure_compare.py" \
      "${official[@]}" "$@" || status=$?
  done
done
echo "--- the pairing, $(( $(date +%s) - start ))s in (status $status)"
# An incomplete pairing exits non-zero, after it has written what it names missing: its
# summaries are printed first, then the gate fails.
"$python" "$root/gpu/ci/measure_ab.py" "$out" "$out/ab.json" "$out/ab.md" --base "$base" \
  --head "$(git -C "$root" rev-parse HEAD)" --runner "github-hosted ubuntu, $(nproc) CPUs" \
  || status=$?
echo "=== BEGIN measure.md ($part)"
cat "$out/ab.md"; echo
echo "=== END measure.md ($part)"
echo "=== BEGIN measure.json ($part)"
cat "$out/ab.json"; echo
echo "=== END measure.json ($part)"
exit "$status"
