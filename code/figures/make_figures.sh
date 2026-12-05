#!/bin/bash
# Regenerate every figure of the manuscript (vector PDF + 300-dpi PNG in manuscript/figures/) from results/.
# Needs Python 3 with numpy, scipy and matplotlib. Usage: code/figures/make_figures.sh [PYTHON]
set -euo pipefail
cd "$(dirname "$0")"
PY=${1:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ls fig_[0-9][0-9]_*.py | xargs -P 2 -I{} nice -n 19 "$PY" {}
echo "figures written to ../../manuscript/figures/"
