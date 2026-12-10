#!/bin/bash
# CPU-only, read-only project mount; /output is the sole writable artifact mount.
set -euo pipefail
PY=/work/.venvs/navdp/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" -u /work/scripts/export_training_tensorboard.py --runs-root /work/runs --output /output > /output/exporter.log 2>&1 &
EXPORT_PID=$!
"$PY" -m tensorboard.main --logdir /output/events --bind_all --port 6006 --reload_interval 15 --load_fast false > /output/tensorboard.log 2>&1 &
BOARD_PID=$!
cleanup() {
    kill "$EXPORT_PID" "$BOARD_PID" 2>/dev/null || true
    wait "$EXPORT_PID" "$BOARD_PID" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
wait -n "$EXPORT_PID" "$BOARD_PID"
