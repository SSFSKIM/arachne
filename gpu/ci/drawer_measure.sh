#!/usr/bin/env bash
# The drawer's measurement on the CI runner (the throwaway branch; M1's rules 1, 2, 3 and 5, and
# rule 4's preparation timed on the runner's CPU, which is not rule 4's reading). It installs
# lavapipe, generates the official streams it is asked for (gpu/ci/official_streams.sh), builds the
# measuring tool (gpu/examples/drawer_measure.rs) as the crate's release profile builds it, runs
# it on the software adapter with the comparison after each case (gpu/ci/measure_compare.py),
# and prints measure.json and measure.md between markers. The job fails when the tool or the
# summary finds a harness failure (a case failed or not run, a comparison missing, presence left
# untested, a stress that did not exercise what it stands for), after printing both.
#
#     bash gpu/ci/drawer_measure.sh <part> <scenes or "none"> [<drawer_measure arguments>...]
#
# Mesa compiles each shader once a process and keeps it in its disk cache for the next process of
# the same job; the cache is sized so that nothing is evicted.
set -euo pipefail
part=$1
scenes=$2
shift 2
root=$(cd "$(dirname "$0")/../.." && pwd)
# A directory of this run's own: the tool refuses one that holds anything.
out=$(mktemp -d "${RUNNER_TEMP:-/tmp}/measure-$part.XXXXXX")
export MESA_SHADER_CACHE_MAX_SIZE=8G
start=$(date +%s)
bash "$root/gpu/ci/software_vulkan.sh"
command -v uv >/dev/null || pipx install uv==0.12.3
if [ "$scenes" != none ]; then
  # The official streams' environment builds pycairo, which needs Cairo's and Pango's headers.
  timeout 600 sudo -n apt-get -o Acquire::Retries=3 install -y -qq --no-install-recommends \
    libcairo2-dev libpango1.0-dev pkg-config
fi
echo "--- the runner"
nproc
lscpu || cat /proc/cpuinfo
cpu_model=$( (lscpu 2>/dev/null | sed -n 's/^Model name: *//p'; sed -n 's/^model name[[:space:]]*: *//p' /proc/cpuinfo 2>/dev/null) | head -1)
echo "CPU: ${cpu_model:-unknown}, $(nproc) CPUs"
free -g
df -h "${RUNNER_TEMP:-/tmp}" | tail -1
dpkg-query -W libvulkan1 mesa-vulkan-drivers
official=()
if [ "$scenes" != none ]; then
  echo "--- the official streams"
  bash "$root/gpu/ci/official_streams.sh" "$out/streams" "$scenes"
  for name in ${scenes//,/ }; do
    official+=(--official "$name=$out/streams/$name.xf")
  done
fi
echo "--- the measuring tool"
(
  source "$root/gpu/ci/toolchain.sh"
  cargo build --release --locked --features bench --example drawer_measure
)
# The comparator's environment: the comparator from this checkout, NumPy and SciPy.
uv venv --quiet --python 3.12 "$out/compare-env"
uv pip install --quiet --python "$out/compare-env/bin/python" numpy scipy pytest "$root/compare"
python=$out/compare-env/bin/python
"$python" -c "import arachne_compare, numpy, scipy; print('comparator', arachne_compare.__file__)"
echo "--- the comparison's and the summary's own tests"
"$python" -m pytest -q -p no:cacheprovider "$root/gpu/ci/test_measure.py"
echo "--- the measurement ($part), $(( $(date +%s) - start ))s in"
status=0
"$root/gpu/target/release/examples/drawer_measure" --door software --out "$out/cases" \
  --compare "$python $root/gpu/ci/measure_compare.py" \
  ${official[@]+"${official[@]}"} "$@" || status=$?
echo "--- the summary, $(( $(date +%s) - start ))s in (the tool exited $status)"
summary=0
"$python" "$root/gpu/ci/measure_summary.py" "$out/cases" "$out/measure.json" "$out/measure.md" \
  --part "$part" --runner "github-hosted ubuntu, $(nproc) CPUs" --cpu-model "${cpu_model:-unknown}" \
  --cpu-count "$(nproc)" --seconds "$(( $(date +%s) - start ))" \
  || summary=$?
echo "=== BEGIN measure.md ($part)"
cat "$out/measure.md"; echo
echo "=== END measure.md ($part)"
echo "=== BEGIN measure.json ($part)"
cat "$out/measure.json"; echo
echo "=== END measure.json ($part)"
echo "the tool exited $status, the summary $summary"
[ "$status" -eq 0 ] && [ "$summary" -eq 0 ]
