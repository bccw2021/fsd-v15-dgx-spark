#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
root=runs/v3-visibility-20261214
(cd V3/visibility && sha256sum --quiet -c SHA256SUMS)
(cd "$root" && sha256sum --quiet -c SHA256SUMS)
python3 -B scripts/check_versions.py
python3 -B -m V3.visibility.calibration --check
python3 -B -m unittest -v V3.visibility.track_head_test
for arm in bound object layers; do
    python3 -B -m V3.visibility.verify "$arm"
    if [[ "$arm" != bound ]]; then
        python3 -B -m V3.visibility.viewer "$arm" --check
        python3 -B -m V3.visibility.browser_test "$arm"
    fi
done
python3 -B -m V3.visibility.evidence --primary-only --check
python3 -B -m V3.visibility.evidence --check
python3 -B -m V3.visibility.curves --check
if [[ ${1:-} == --full ]]; then
    bash V3/visibility/run.sh unittest -v V3.visibility.test_visibility
    for arm in bound object layers; do python3 -B -m V3.visibility.score "$arm" --check; done
    for arm in velocity taper texture constant; do python3 -B -m V3.visibility.score "$arm" --partial --check; done
fi
