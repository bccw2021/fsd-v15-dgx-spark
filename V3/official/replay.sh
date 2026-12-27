#!/usr/bin/env bash
# Regenerate outputs in a fresh host directory. No writes to the archived run.
set -euo pipefail
cd "$(dirname "$0")/../.."
archive=runs/v3-official-20261214
name=${1:?Provide a new run directory name under runs}
[[ "$name" =~ ^v3-official-replay-[a-zA-Z0-9-]+$ ]] || exit 2
out="runs/$name"
shift
tasks=("$@")
if (( ${#tasks[@]} == 0 )); then tasks=(draft native retake high late); fi
for task in "${tasks[@]}"; do
 case "$task" in
 draft|draft_full|native|retake|high|still|real|camera|adapted|late|late_full|control|bypass|bypass_full|matched|matched_full|prior|clean|fidelity|detail|rim|early|support|steady|consensus|returning) ;;
 *) echo "Unknown experiment $task" >&2; exit 2 ;;
 esac
done
mkdir "$out"
cp -R "$archive/observed" "$archive/upstream.json" "$out/"
printf "%s\n" "${tasks[@]}" > "$out/tasks.txt"
docker run --rm --network none --gpus all --shm-size=2g --user "$(id -u):$(id -g)" -w /work \
 --mount "type=bind,src=$PWD,dst=/work,readonly" --mount "type=bind,src=$PWD/$out,dst=/work/$archive" \
 --mount "type=bind,src=$HOME/.cache/huggingface/hub/models--byeongjun-park--FlashRender,dst=/hf,readonly" \
 -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=17 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=1 \
 -e HOME=/tmp -e XDG_CACHE_HOME=/tmp -e HF_HUB_OFFLINE=1 -e TOKENIZERS_PARALLELISM=false \
 sha256:eea3fe49e8a583008e4ea66fbeb36b2a7a111db8e1e322d2f310fd697baad95b \
 .venvs/depth/bin/python -B -u -m V3.official.worker load "${tasks[@]}" 2>&1 | tee "$out/gpu.log"
if grep -q '^failed ' "$out/gpu.log"; then exit 1; fi
for task in "${tasks[@]}"; do
 n=7
 if [[ "$task" == *_full ]]; then n=47; fi
 test -s "$out/${task%_full}-$n.json"
done
