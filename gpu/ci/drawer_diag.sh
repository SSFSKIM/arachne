#!/usr/bin/env bash
# The drawer's diagnosis on the CI runner (the measurement branch, never merged): lavapipe, the
# diagnosing tool (gpu/examples/drawer_diag.rs) built as the crate's release profile builds it,
# its unit tests, the shape of every pipeline the drawer makes and of each controlled variant,
# then one part:
#
# - `compile`: each pipeline made alone and cold, a process each with an empty Mesa shader cache
#   of its own (its size afterwards recorded), most telling first; a pipeline past its own limit,
#   or one the job's budget no longer reaches, is recorded by name; `DIAG_PIPES` (a comma list)
#   makes only those;
# - any other part: frames drawn (`drawer_diag warm`, its arguments forwarded) with the comparison
#   after each case (gpu/ci/diag_compare.py), on the official streams named (or `none`), which are
#   generated first.
#
#     bash gpu/ci/drawer_diag.sh compile
#     bash gpu/ci/drawer_diag.sh <part> <scenes or "none"> [<drawer_diag warm arguments>...]
#
# measure.json and measure.md are printed between markers. The job fails when the tool or the
# summary finds a harness failure, after printing both. Past the budget (DIAG_BUDGET_S from the
# start, inside the gate's timeout) no case and no compile starts.
set -euo pipefail
part=$1
shift
scenes=none
if [ "$part" != compile ]; then
  scenes=$1
  shift
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
out=$(mktemp -d "${RUNNER_TEMP:-/tmp}/diag-$part.XXXXXX")
start=$(date +%s)
deadline=$(( start + ${DIAG_BUDGET_S:-19200} ))
export MESA_SHADER_CACHE_MAX_SIZE=8G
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
cpu_model=$(awk -F': *' '/^model name/ { print $2; exit }' /proc/cpuinfo || true)
echo "CPU: ${cpu_model:-unknown}, $(nproc) CPUs"
free -g
dpkg-query -W libvulkan1 mesa-vulkan-drivers
echo "--- the diagnosing tool and its tests"
(
  source "$root/gpu/ci/toolchain.sh"
  cargo build --release --locked --features bench --example drawer_diag
  cargo test --release --locked --features bench --example drawer_diag
)
tool=$root/gpu/target/release/examples/drawer_diag
echo "--- the shapes, $(( $(date +%s) - start ))s in"
status=0
"$tool" shape --out "$out/shape.json" || status=$?
# A module that does not validate is a fault of this branch's: nothing is measured past it.
if [ -f "$out/shape.json" ] && ! python3 - "$out/shape.json" <<'EOF'
import json
import sys

shape = json.load(open(sys.argv[1]))
bad = [f"{v['name']}: {v['error']}" for v in shape["variants"] if "error" in v]
for b in bad:
    print("SHAPE ERROR", b)
sys.exit(1 if bad else 0)
EOF
then
  echo "drawer_diag: a pipeline's module does not validate; nothing is measured" >&2
  exit 1
fi
summary_args=(--shape "$out/shape.json")
if [ "$part" = compile ]; then
  # The drawer's resolve first, then each variant that differs from it in one respect, then the
  # rest of the drawer's pipelines; the diagnosis's own last.
  order=(resolve-exact resolve-nof64 resolve-116 private-116 private-512 resolve-counting
    lists-layer-exact lists-tri-exact lists-block-exact lists-layer-exact-nof64
    resolve-approximate lists-tri-approximate lists-layer-approximate lists-block-approximate
    diag diag-peel64 diag-wg)
  known=$("$tool" pipes | cut -f1 | sort | tr '\n' ' ')
  listed=$(printf '%s\n' "${order[@]}" | sort | tr '\n' ' ')
  if [ "$known" != "$listed" ]; then
    echo "drawer_diag: the compile order ($listed) is not the tool's pipelines ($known)" >&2
    exit 2
  fi
  if [ -n "${DIAG_PIPES:-}" ]; then
    only=()
    for pipe in "${order[@]}"; do
      case ",$DIAG_PIPES," in *",$pipe,"*) only+=("$pipe") ;; esac
    done
    [ ${#only[@]} -gt 0 ] || { echo "drawer_diag: DIAG_PIPES names no pipeline" >&2; exit 2; }
    order=("${only[@]}")
  fi
  : > "$out/compile.jsonl"
  for pipe in "${order[@]}"; do
    left=$(( deadline - $(date +%s) ))
    if [ "$left" -lt 120 ]; then
      printf '{"name": "%s", "skipped": "past the job budget"}\n' "$pipe" >> "$out/compile.jsonl"
      continue
    fi
    limit=$(( left < ${DIAG_PIPE_LIMIT_S:-5400} ? left : ${DIAG_PIPE_LIMIT_S:-5400} ))
    cache=$(mktemp -d "${RUNNER_TEMP:-/tmp}/mesa-$pipe.XXXXXX")
    echo "--- $pipe (cold, at most ${limit}s), $(( $(date +%s) - start ))s in"
    code=0
    MESA_SHADER_CACHE_DIR=$cache timeout "$limit" "$tool" compile --pipe "$pipe" --door software \
      --draw > "$out/compile-$pipe.log" 2>&1 || code=$?
    cat "$out/compile-$pipe.log"
    bytes=$(du -sb "$cache" | cut -f1)
    line=$(sed -n 's/^COMPILE //p' "$out/compile-$pipe.log" | tail -1)
    python3 - "$pipe" "$code" "$bytes" "$limit" "$line" >> "$out/compile.jsonl" <<'EOF'
import json
import sys

pipe, code, size, limit, line = sys.argv[1:6]
r = json.loads(line) if line else {"name": pipe}
r["exit"] = int(code)
r["cache_bytes"] = int(size)
r["limit_s"] = int(limit)
if int(code) == 124:
    r["error"] = f"past its limit of {limit} s"
elif int(code) != 0:
    r["error"] = f"exit {code}"
print(json.dumps(r))
EOF
    rm -rf "$cache"
  done
  summary_args+=(--compile "$out/compile.jsonl")
  python=python3
else
  official=()
  if [ "$scenes" != none ]; then
    echo "--- the official streams"
    bash "$root/gpu/ci/official_streams.sh" "$out/streams" "$scenes"
    for name in ${scenes//,/ }; do
      official+=(--official "$name=$out/streams/$name.xf")
    done
  fi
  # The comparator's environment: the comparator from this checkout, NumPy and SciPy.
  uv venv --quiet --python 3.12 "$out/compare-env"
  uv pip install --quiet --python "$out/compare-env/bin/python" numpy scipy pytest "$root/compare"
  python=$out/compare-env/bin/python
  echo "--- the comparison's and the summary's own tests"
  "$python" -m pytest -q -p no:cacheprovider "$root/gpu/ci/test_diag.py"
  echo "--- the frames ($part), $(( $(date +%s) - start ))s in"
  "$tool" warm --door software --out "$out/cases" \
    --compare "$python $root/gpu/ci/diag_compare.py" --deadline "$deadline" \
    ${official[@]+"${official[@]}"} "$@" || status=$?
  summary_args+=(--cases "$out/cases")
fi
echo "--- the summary, $(( $(date +%s) - start ))s in (the tool exited $status)"
summary=0
"$python" "$root/gpu/ci/diag_summary.py" --label lavapipe --part "$part" \
  --runner "github-hosted ubuntu, $(nproc) CPUs" --cpu-model "${cpu_model:-unknown}" \
  --cpu-count "$(nproc)" --seconds "$(( $(date +%s) - start ))" \
  --json "$out/measure.json" --md "$out/measure.md" "${summary_args[@]}" || summary=$?
echo "=== BEGIN measure.md ($part)"
cat "$out/measure.md"; echo
echo "=== END measure.md ($part)"
echo "=== BEGIN measure.json ($part)"
cat "$out/measure.json"; echo
echo "=== END measure.json ($part)"
echo "=== BEGIN shape.json ($part)"
cat "$out/shape.json"; echo
echo "=== END shape.json ($part)"
echo "the tool exited $status, the summary $summary"
[ "$status" -eq 0 ] && [ "$summary" -eq 0 ]
