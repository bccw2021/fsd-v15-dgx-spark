#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dest=runs/v3-official-20261214
mkdir -p "$dest"
exec docker run --rm --name fsd-v3-official-20261214 --network none --gpus all --shm-size=2g --user "$(id -u):$(id -g)" -w /work \
 --mount "type=bind,src=$PWD,dst=/work,readonly" --mount "type=bind,src=$PWD/$dest,dst=/work/$dest" \
 --mount "type=bind,src=$HOME/.cache/huggingface/hub/models--byeongjun-park--FlashRender,dst=/hf,readonly" \
 -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=17 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
 sha256:eea3fe49e8a583008e4ea66fbeb36b2a7a111db8e1e322d2f310fd697baad95b \
 .venvs/depth/bin/python -B -u -m "$@"
