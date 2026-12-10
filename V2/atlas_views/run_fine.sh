#!/bin/bash
# Run one added arm (clean cache + velocity correction) against the sealed inputs.
set -eu
cd "$(dirname "$0")/../.."
d=runs/v2-atlas-fine-ablation
mkdir -p "$d"
(cd "$d" && sha256sum --quiet -c PLAN.sha256)
case "$1" in ablation) module="fine_ablation"; shift;; *) exit 2;; esac
opts=(--rm)
if [[ -n "${JOB:-}" ]]; then opts+=(-d --name "$JOB"); fi
exec docker run "${opts[@]}" --network none --gpus all --shm-size=2g --user "$(id -u):$(id -g)" -w /work \
 --mount "type=bind,src=$PWD,dst=/work,readonly" --mount "type=bind,src=$PWD/$d,dst=/work/$d" \
 -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
 -e PYTHONHASHSEED=17 -e XDG_CACHE_HOME=/tmp/cache -e HOME=/tmp \
 sha256:eea3fe49e8a583008e4ea66fbeb36b2a7a111db8e1e322d2f310fd697baad95b \
 .venvs/depth/bin/python -u -m "V2.atlas_views.$module" "$@"
