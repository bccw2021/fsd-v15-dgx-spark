#!/bin/bash
# Host CPU, only after prediction and paired interventions finish.
set -euo pipefail
cd "$(dirname "$0")/.."
folder=runs/v3-flashrender-20261213/${1:-replay}
if [[ "${2:-}" == "--check" ]]; then
    args=(--check)
else
    args=()
fi
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 -B -m V3.evaluate "$folder" "${args[@]}"
python3 -B -m V3.verify "$folder" "${args[@]}"
python3 -B -m V3.viewer "$folder" "${args[@]}"
python3 -B -m V3.report "$folder" "${args[@]}"
python3 -B -m V3.test_viewer "$folder"
