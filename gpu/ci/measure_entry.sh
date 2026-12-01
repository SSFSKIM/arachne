#!/usr/bin/env bash
# The drawer's measurement on a GPU host: the same measurement and the same measure.json as the
# CI runner's (gpu/ci/drawer_measure.sh), drawn on the card (the ordinary door), inside the probes
# image built at this branch's head, whose build stage compiles the measuring tool with the other
# `bench` examples.
#
#     measure_entry.sh <streams dir> <out dir> --expect-revision <sha> --admitted <admitted.json>
#         [<drawer_measure arguments>...]
#
# Both the revision and the admitted list are required. Before anything is drawn:
# - the forge's start check (start_check.py, the image's own) admits the device: a pin of the list
#   that matches it field for field, whose id is its digest, with the owner's approval and
#   approval reference, and never a test copy of the list; the pin it admitted is handed to the
#   tool, which refuses a drawer on any other device;
# - the tool refuses a build of another revision;
# - the process is pinned to CPUs 0 and 1 (rule 4 reads the core's preparation on two pinned
#   threads): the wrapper fails if the affinity cannot be set, and the tool records the CPUs it
#   observes and refuses any other set;
# - `<out dir>` must be new or empty: a sitting's pin check, pilot and full run each write into
#   a directory of their own.
#
# `<streams dir>` holds spheres.xf, arrows.xf and points.xf with their counts (spheres.json, ...),
# as gpu/ci/official_streams.sh writes them. Exits nonzero when the tool or the summary found a
# harness failure, after printing the summary.
set -euo pipefail
usage="usage: measure_entry.sh <streams dir> <out dir> --expect-revision <sha> --admitted <admitted.json> [<drawer_measure arguments>...]"
[ $# -ge 2 ] || { echo "$usage" >&2; exit 2; }
streams=$1
out=$2
shift 2
revision=
admitted=
while [ $# -gt 0 ]; do
  case $1 in
    --expect-revision) revision=${2:-}; shift 2 ;;
    --admitted) admitted=${2:-}; shift 2 ;;
    *) break ;;
  esac
done
if [ -z "$revision" ] || [ -z "$admitted" ]; then
  echo "$usage" >&2
  exit 2
fi
if [ -e "$out" ] && [ -n "$(ls -A "$out")" ]; then
  echo "measure_entry: $out is not empty; each run writes into a directory of its own" >&2
  exit 2
fi
root=${ENGINE:-/src/engine}
tool=${DRAWER_MEASURE:-${CARGO_TARGET_DIR:-$root/gpu/target}/release/examples/drawer_measure}
python=${MEASURE_PYTHON:-/opt/arachne/bin/python}
check=${START_CHECK:-/usr/local/lib/arachne/start_check.py}
mkdir -p "$out"
start=$(date +%s)
echo "--- the start check ($check)"
checked=$("$python" "$check" "$admitted") || {
  echo "measure_entry: the start check refused this device; nothing is drawn" >&2
  exit 3
}
echo "$checked"
pin=$(printf '%s\n' "$checked" | sed -n 's/^pin: //p' | tail -1)
[ -n "$pin" ] || { echo "measure_entry: the start check printed no pin" >&2; exit 3; }
echo "--- the CPUs"
command -v taskset >/dev/null || { echo "measure_entry: no taskset; cannot pin to CPUs 0 and 1" >&2; exit 4; }
taskset -c 0,1 true || { echo "measure_entry: cannot pin to CPUs 0 and 1" >&2; exit 4; }
nproc --all
lscpu || cat /proc/cpuinfo
cpu_model=$( (lscpu 2>/dev/null | sed -n 's/^Model name: *//p'; sed -n 's/^model name[[:space:]]*: *//p' /proc/cpuinfo 2>/dev/null) | head -1)
echo "CPU: ${cpu_model:-unknown}, $(nproc --all) CPUs"
sha256sum "$streams"/*.xf
status=0
taskset -c 0,1 "$tool" --door gpu --out "$out/cases" \
  --compare "$python $root/gpu/ci/measure_compare.py" \
  --official "spheres=$streams/spheres.xf" --official "arrows=$streams/arrows.xf" \
  --official "points=$streams/points.xf" --contract --kit --stress --sweep --conservative \
  --expect-revision "$revision" --expect-pin "$pin" --expect-affinity 0-1 "$@" || status=$?
summary=0
if [ -f "$out/cases/manifest.json" ]; then
  "$python" "$root/gpu/ci/measure_summary.py" "$out/cases" "$out/measure.json" "$out/measure.md" \
    --part card --runner "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo 'a GPU host'), $(nproc --all) CPUs, the tool pinned to CPUs 0 and 1" \
    --cpu-model "${cpu_model:-unknown}" --cpu-count "$(nproc --all)" \
    --seconds "$(( $(date +%s) - start ))" || summary=$?
  echo "=== BEGIN measure.md (card)"
  cat "$out/measure.md"; echo
  echo "=== END measure.md (card)"
fi
echo "measure_entry: the tool exited $status, the summary $summary"
[ "$status" -eq 0 ] && [ "$summary" -eq 0 ]
