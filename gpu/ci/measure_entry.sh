#!/usr/bin/env bash
# The drawer's measurement on a GPU host: the same measurement and the same measure.json as the
# CI runner's (gpu/ci/drawer_measure.sh), drawn on the card (the ordinary door), inside the probes
# image built at this branch's head, whose build stage compiles the measuring tool with the other
# `bench` examples. It prints first the pin it observes and the revision it was built at, and
# draws nothing when either differs from what the sitting asked for (`--expect-revision`,
# `--admitted`). The core's preparation runs on two pinned CPUs (the process is pinned to CPUs 0
# and 1), as rule 4 reads it.
#
#     measure_entry.sh <streams dir> <out dir> --expect-revision <sha> --admitted <admitted.json>
#         [<drawer_measure arguments>...]
#
# `<streams dir>` holds spheres.xf, arrows.xf and points.xf with their counts (spheres.json, ...),
# as gpu/ci/official_streams.sh writes them.
set -euo pipefail
streams=$1
out=$2
shift 2
root=${ENGINE:-/src/engine}
tool=${DRAWER_MEASURE:-${CARGO_TARGET_DIR:-$root/gpu/target}/release/examples/drawer_measure}
python=${MEASURE_PYTHON:-/opt/arachne/bin/python}
mkdir -p "$out/cases"
start=$(date +%s)
sha256sum "$streams"/*.xf
pinned=()
if command -v taskset >/dev/null; then
  pinned=(taskset -c 0,1)
fi
status=0
${pinned[@]+"${pinned[@]}"} "$tool" --door gpu --out "$out/cases" \
  --compare "$python $root/gpu/ci/measure_compare.py" \
  --official "spheres=$streams/spheres.xf" --official "arrows=$streams/arrows.xf" \
  --official "points=$streams/points.xf" --contract --kit --stress --sweep --bound-cost --depth-probe "$@" || status=$?
"$python" "$root/gpu/ci/measure_summary.py" "$out/cases" "$out/measure.json" "$out/measure.md" \
  --part card --runner "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo 'a GPU host'), $(nproc) CPUs, the tool pinned to CPUs 0 and 1" \
  --seconds "$(( $(date +%s) - start ))"
echo "=== BEGIN measure.md (card)"
cat "$out/measure.md"; echo
echo "=== END measure.md (card)"
exit "$status"
