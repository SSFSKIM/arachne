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
# - `<out dir>` must be new or empty: a sitting's pin check, pilots and full run each write into
#   a directory of their own;
# - the forwarded arguments may not name the revision, the pin, the door, the CPUs, the core's
#   threads or the output: those are this wrapper's.
#
# A sitting runs, each into its own empty directory: `--pin-only`; the mesh pilot
# `--only kit-orbit-0` (a kit fixture of meshes: it reaches the raster pipeline, gives the
# conservative reading or its named absence, and its drawn boxes reconcile with their pixel sum
# or the summary fails); the arrows pilot `--only official-arrows-50-1920x1080` (no triangles);
# then the full run with no `--only` (the loop bound's price and each official frame's synthetic
# depth probe included: `--bound-cost --depth-probe`).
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
# The checked provenance is this wrapper's to set: a forwarded argument may not replace the
# revision, the admitted pin, the door, the CPUs, the core's two threads, or where the run writes.
for arg in "$@"; do
  case $arg in
    --expect-revision|--expect-pin|--expect-affinity|--admitted|--door|--threads|--out|--compare)
      echo "measure_entry: $arg is set by this wrapper and may not be forwarded" >&2
      exit 2 ;;
  esac
done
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
cpu_model=$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo || true)
echo "CPU: ${cpu_model:-unknown}, $(nproc --all) CPUs"
sha256sum "$streams"/*.xf
status=0
taskset -c 0,1 "$tool" --door gpu --out "$out/cases" \
  --compare "$python $root/gpu/ci/measure_compare.py" \
  --official "spheres=$streams/spheres.xf" --official "arrows=$streams/arrows.xf" \
  --official "points=$streams/points.xf" --contract --kit --stress --sweep --conservative \
  --bound-cost --depth-probe \
  --threads 2 --expect-revision "$revision" --expect-pin "$pin" --expect-affinity 0-1 "$@" || status=$?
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
