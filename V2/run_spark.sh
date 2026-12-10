#!/usr/bin/env bash
# Run a new V2 experiment with the locally installed NVIDIA image and the archived road replay.
set -eu
if [ "$#" -lt 1 ]; then
  echo 'Usage: bash V2/run_spark.sh runs/NEW-RUN [--clip day|night|both] [--anchors 80 480] [--with-reference]' >&2
  exit 2
fi
project=$(cd "$(dirname "$0")/.." && pwd -P)
run=$(realpath -m -- "$project/$1")
shift
case "$run" in
  "$project"/runs/*) ;;
  *) echo 'Specify a new experiment under runs/.' >&2; exit 2 ;;
esac
relative=${run#"$project"/}
mkdir -p -- "$run"
exec docker run --rm --network none --gpus all --shm-size=4g \
  --user "$(id -u):$(id -g)" -w /work \
  --mount "type=bind,src=$project,dst=/work,readonly" \
  --mount "type=bind,src=$run,dst=/work/$relative" \
  --mount "type=bind,src=$project/V1/data/hub,dst=/cache,readonly" \
  -e PYTHONPATH=/work -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=17 \
  -e XDG_CACHE_HOME=/tmp/v2-cache -e OMP_NUM_THREADS=3 \
  sha256:eea3fe49e8a583008e4ea66fbeb36b2a7a111db8e1e322d2f310fd697baad95b \
  .venvs/depth/bin/python -m V2.infer "$@" --run "$relative"
