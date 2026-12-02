#!/usr/bin/env bash
# The drawer's measurement on a GPU host: the same measurement and the same measure.json as the
# CI runner's (gpu/ci/drawer_measure.sh), drawn on the card (the ordinary door), inside the probes
# image built at this branch's head, whose build stage compiles the measuring tool with the other
# `bench` examples.
#
#     measure_entry.sh <streams dir> <out dir> --expect-revision <sha> --admitted <admitted.json>
#         [<drawer_measure arguments>...]
#     measure_entry.sh <streams dir> <out dir> --expect-revision <sha> --admitted <admitted.json>
#         --diag [<drawer_diag warm arguments>...]
#
# `--diag` runs the drawer's diagnosis (gpu/examples/drawer_diag.rs) instead, after the same
# checks: every pipeline's shape; each pipeline the drawer makes and each controlled variant made
# alone, its own process on the card (`drawer_diag compile --door gpu --draw`, in the order
# `drawer_diag pipes` lists them, each within DIAG_PIPE_LIMIT_S, default 5400), with the driver's
# shader cache's bytes before and after each when `__GL_SHADER_DISK_CACHE_PATH` names it (a cache
# kept on the host and mounted, so that a second sitting reads what a kept cache saves); then the
# frames (`drawer_diag warm`: the kit frame's passes, the resolve's ladder, the workgroup resolve,
# the peels against the core, the baseline, the spheres' depths) on CPUs 0 and 1, with the same
# revision, pin and CPU checks as the measurement; then, where diag-peel64 was made and drawn
# alone, the peel by the core's depths in a warm invocation of its own (cases-peel64/, with
# DIAG_TRACE: a process that dies in it takes no other step's cases with it); then
# diag_summary.py's measure.json and measure.md (`--label card`), and measure-peel64.json and
# measure-peel64.md for the peel's own invocation.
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
# depth probe included: `--bound-cost --depth-probe`). Other streams (a mounted directory of their
# own) are forwarded as `--stream <name>=<file>` with `--stream-frames <n>` and drawn alone with
# `--only official-<name>`: outside the scale scenes' contract, their frames spread over each
# stream, each file's sha256 printed here and kept in the manifest.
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
diag=0
if [ "${1:-}" = --diag ]; then
  diag=1
  shift
fi
# The checked provenance is this wrapper's to set: a forwarded argument may not replace the
# revision, the admitted pin, the door, the CPUs, the core's two threads, or where the run writes.
# A forwarded `--stream <name>=<file>` (a stream outside the scale scenes' contract) is hashed below
# beside the scale streams.
extra=()
previous=
for arg in "$@"; do
  case $arg in
    --expect-revision|--expect-pin|--expect-affinity|--admitted|--door|--threads|--out|--compare)
      echo "measure_entry: $arg is set by this wrapper and may not be forwarded" >&2
      exit 2 ;;
  esac
  if [ "$previous" = --stream ]; then
    extra+=("${arg#*=}")
  fi
  previous=$arg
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
sha256sum "$streams"/*.xf ${extra[@]+"${extra[@]}"}
status=0
# One compile's reading as a JSON line: the tool's, with its exit and the driver's cache bytes.
merge='
import json, sys
pipe, code, before, after, line = sys.argv[1:6]
r = json.loads(line) if line else {"name": pipe}
r["exit"] = int(code)
r["cache_bytes_before"] = int(before)
r["cache_bytes"] = int(after)
if int(code) == 124:
    r["error"] = "past its limit"
elif int(code) != 0:
    r["error"] = f"exit {code}"
print(json.dumps(r))
'
if [ "$diag" = 1 ]; then
  dtool=${DRAWER_DIAG:-${CARGO_TARGET_DIR:-$root/gpu/target}/release/examples/drawer_diag}
  cache=${__GL_SHADER_DISK_CACHE_PATH:-}
  cache_bytes() { if [ -n "$cache" ] && [ -d "$cache" ]; then du -sb "$cache" | cut -f1; else echo 0; fi; }
  echo "--- the driver's shader cache: ${cache:-not named} ($(cache_bytes) bytes)"
  echo "--- the shapes"
  shaped=0
  "$dtool" shape --out "$out/shape.json" || shaped=$?
  : > "$out/compile.jsonl"
  for pipe in $("$dtool" pipes | cut -f1); do
    before=$(cache_bytes)
    echo "--- $pipe, $(( $(date +%s) - start ))s in"
    code=0
    taskset -c 0,1 timeout "${DIAG_PIPE_LIMIT_S:-5400}" "$dtool" compile --pipe "$pipe" \
      --door gpu --draw > "$out/compile-$pipe.log" 2>&1 || code=$?
    cat "$out/compile-$pipe.log"
    line=$(sed -n 's/^COMPILE //p' "$out/compile-$pipe.log" | tail -1)
    "$python" -c "$merge" "$pipe" "$code" "$before" "$(cache_bytes)" "$line" >> "$out/compile.jsonl"
  done
  # The peel by the core's depths is drawn by a warm invocation of its own: a frames process that
  # drew it died on lavapipe three times in its first case (every case after it lost), the cause
  # not found. It is drawn only where its pipeline was made and drawn alone above. A forwarded
  # `--steps` decides the first invocation's steps.
  peel64=1
  if ! "$python" - "$out/compile.jsonl" <<'EOF'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
made = any(r.get("name") == "diag-peel64" and r.get("exit") == 0 and "error" not in r for r in rows)
sys.exit(0 if made else 1)
EOF
  then
    echo "--- diag-peel64 was not made and drawn alone: the peel by the core's depths is not drawn"
    peel64=0
  fi
  runner="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo 'a GPU host'), $(nproc --all) CPUs, the tool pinned to CPUs 0 and 1"
  echo "--- the frames, $(( $(date +%s) - start ))s in"
  taskset -c 0,1 "$dtool" warm --door gpu --out "$out/cases" \
    --compare "$python $root/gpu/ci/diag_compare.py" --official "spheres=$streams/spheres.xf" \
    --arms exact,approximate --threads 2 --expect-revision "$revision" --expect-pin "$pin" \
    --expect-affinity 0-1 --steps split,ladder,wg,peel,baseline,counts "$@" || status=$?
  summary=0
  "$python" "$root/gpu/ci/diag_summary.py" --label card --part card \
    --runner "$runner" --cpu-model "${cpu_model:-unknown}" --cpu-count "$(nproc --all)" \
    --seconds "$(( $(date +%s) - start ))" --shape "$out/shape.json" \
    --compile "$out/compile.jsonl" --cases "$out/cases" \
    --json "$out/measure.json" --md "$out/measure.md" || summary=$?
  if [ "$peel64" = 1 ]; then
    echo "--- the peel by the core's depths, its own invocation, $(( $(date +%s) - start ))s in"
    DIAG_TRACE=1 taskset -c 0,1 "$dtool" warm --door gpu --out "$out/cases-peel64" \
      --compare "$python $root/gpu/ci/diag_compare.py" --official "spheres=$streams/spheres.xf" \
      --arms exact --threads 2 --expect-revision "$revision" --expect-pin "$pin" \
      --expect-affinity 0-1 "$@" --steps peel64 || status=$?
    "$python" "$root/gpu/ci/diag_summary.py" --label card --part card-peel64 \
      --runner "$runner" --cpu-model "${cpu_model:-unknown}" --cpu-count "$(nproc --all)" \
      --seconds "$(( $(date +%s) - start ))" --cases "$out/cases-peel64" \
      --json "$out/measure-peel64.json" --md "$out/measure-peel64.md" || summary=$?
    echo "=== BEGIN measure-peel64.md (card)"
    cat "$out/measure-peel64.md"; echo
    echo "=== END measure-peel64.md (card)"
  fi
  echo "=== BEGIN measure.md (card)"
  cat "$out/measure.md"; echo
  echo "=== END measure.md (card)"
  echo "--- the driver's shader cache: $(cache_bytes) bytes"
  echo "measure_entry: the diagnosis exited $status, its shapes $shaped, the summary $summary"
  [ "$status" -eq 0 ] && [ "$shaped" -eq 0 ] && [ "$summary" -eq 0 ]
  exit
fi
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
