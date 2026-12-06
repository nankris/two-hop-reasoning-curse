#!/bin/sh
# Run from any directory; all caches and outputs stay inside this experiment.
set -eu
cd "$(dirname "$0")/.."
mkdir -p .uv-cache .tmp .mplconfig .cache
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$PWD/.uv-cache" TMPDIR="$PWD/.tmp" MPLCONFIGDIR="$PWD/.mplconfig" XDG_CACHE_HOME="$PWD/.cache"
python -u code/sweep_runner.py
python code/summarize_sweeps.py
python code/write_report.py
