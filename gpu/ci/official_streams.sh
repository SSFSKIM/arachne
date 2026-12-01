#!/usr/bin/env bash
# The official scale streams: C5.3's `benchmarks/scale` at a fixed revision of `c53-m5`, built in a
# checkout and an environment of their own, never inside a timed run. Each stream is what
# `run.py --save <dir>` writes (`<scene>.xf` and its counts, `<scene>.json`), made by run.py's own
# builders and store at run.py's defaults (100 timed frames and one warm-up, 1920 x 1080, CE's
# light, each scene's own count); run.py --save would then time the core on them, which nothing
# here reads, so that step is not run.
#
#     bash gpu/ci/official_streams.sh <out dir> [<scenes: spheres,arrows,points>] [<revision>]
set -euo pipefail
out=$(mkdir -p "$1" && cd "$1" && pwd)
scenes=${2:-spheres,arrows,points}
rev=${3:-93f9fdb003fa40f717537a5a4c7ec727cfad9425}
root=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
command -v uv >/dev/null || pipx install uv==0.12.3
start=$(date +%s)
git -C "$root" fetch --quiet --no-tags --depth 1 origin "$rev"
git -C "$root" worktree add --quiet --detach "$work/src" "$rev"
echo "official streams: c53-m5 at $(git -C "$work/src" rev-parse HEAD)"
(cd "$work/src" && UV_PROJECT_ENVIRONMENT="$work/venv" uv sync --quiet --locked --no-dev --extra core --python 3.12)
echo "official streams: the environment in $(( $(date +%s) - start ))s"
cd "$work/src"
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$work/venv/bin/python" - "$out" "$scenes" <<'EOF'
import sys
import time
from pathlib import Path

sys.path.insert(0, "benchmarks/scale")
import run  # noqa: E402  (run.py's own store)
import scenes  # noqa: E402

import arachne_core  # noqa: E402

out = Path(sys.argv[1])
print(f"official streams: arachne_core XF {'.'.join(map(str, arachne_core.XF_VERSION))}")
for name in sys.argv[2].split(","):
    start = time.perf_counter()
    # run.py's defaults: --frames 100 (one more drawn first, not counted), --size 1920x1080,
    # --light ce, the scene's own count.
    built = scenes.SCENES[name](scenes.COUNTS[name], 100 + 1, size=(1920, 1080), light="ce")
    run._store(out, built)
    size = (out / f"{name}.xf").stat().st_size
    print(
        f"official streams: {name} n={built.count} records={built.records}"
        f" instances={built.instances} factored={built.factored}"
        f" frames={len(built.frames)} {size / 1e6:.1f} MB"
        f" in {time.perf_counter() - start:.1f}s"
    )
EOF
cd "$root"
git worktree remove --force "$work/src"
sha256sum "$out"/*.xf
echo "official streams: done in $(( $(date +%s) - start ))s"
