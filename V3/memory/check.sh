#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
(cd V3/memory && sha256sum -c --quiet SHA256SUMS)
(cd runs/v3-memory-20261213 && sha256sum -c --quiet SHA256SUMS)
python3 -B scripts/check_versions.py
python3 -B -m unittest -v V3.memory.test_memory V3.memory.gate_test V3.memory.data_test V3.memory.vehicle_test V3.memory.score_test
python3 -B -m V3.memory.history_check --check
python3 -B -m V3.memory.vehicle_score --check
python3 -B -m V3.memory.guard_score --vehicles --check
python3 -B -m V3.memory.verify --check
python3 -B -m V3.memory.viewer --check --browser
if [[ ${1:-} == --full ]];then
    python3 -B -m V3.memory.data --check --decode
    python3 -B -m V3.memory.history both --check
    python3 -B -m V3.memory.vehicle_labels --check
    python3 -B -m V3.memory.vehicle_cutoff --check
    python3 -B -m V3.memory.score long track focus --check
    python3 -B -m V3.memory.guard_score --check
    python3 -B -m V3.memory.vehicle_score --check --redetect
    python3 -B -m V3.memory.guard_score --vehicles --check --redetect
fi
