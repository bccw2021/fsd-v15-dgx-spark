#!/bin/bash
# Read-only checks for the sealed V3 single-camera experiment.
set -euo pipefail
cd "$(dirname "$0")/../.."
(cd V3/turn && sha256sum --quiet -c SHA256SUMS)
(cd runs/v3-turn-20261213 && sha256sum --quiet -c SHA256SUMS)
python3 -B scripts/check_versions.py
bash V3/turn/run.sh V3.turn.frozen
bash V3/turn/run.sh unittest -v V3.turn.test_fit V3.turn.test_adapter V3.turn.test_extra V3.turn.test_source
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 -B -m unittest -v V3.turn.test_score
python3 -B -m V3.turn.requests --check
python3 -B -m V3.turn.verify --check
python3 -B -m V3.turn.summarize --check
python3 -B -m V3.turn.report --check
python3 -B -m V3.turn.test_page
