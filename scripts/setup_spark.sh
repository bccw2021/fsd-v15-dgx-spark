#!/usr/bin/env bash
# Run inside the NVIDIA PyTorch image with the bundle mounted at /work.
set -euo pipefail
profile=${1:-}
case "$profile" in
  depth) packages=('timm==1.0.31' 'huggingface-hub>=1,<3' 'safetensors>=0.5' 'av>=14.1' 'pillow>=11.3' pillow-heif click matplotlib) ;;
  dino) packages=('transformers==4.57.6' 'huggingface-hub>=0.34,<1' 'safetensors>=0.5' 'pillow>=10') ;;
  *) echo 'Usage: bash scripts/setup_spark.sh {depth|dino}' >&2; exit 2 ;;
esac

bundle_dir=$(cd "$(dirname "$0")/.." && pwd -P)
env_dir="$bundle_dir/.venvs/$profile"
# Invoke the container's interpreter even when a profile is already active.
base_python=$(python3 -c 'import sys; print(sys._base_executable)')
"$base_python" -c 'import sys,torch,torchvision; assert sys.version_info >= (3,11); assert torch.version.cuda, "Use the NVIDIA CUDA PyTorch container"'
"$base_python" -m venv --system-site-packages "$env_dir"
env_python="$env_dir/bin/python"
# The NGC constraints file pins many unrelated libraries. Replace it for this
# venv install only. Keep the installed binary stack, including its local version.
"$base_python" - <<'PY' > "$env_dir/container-constraints.txt"
from importlib.metadata import version
for package in ("torch", "torchvision", "numpy"):
    print(f"{package}=={version(package)}")
PY
PIP_CONSTRAINT="$env_dir/container-constraints.txt" "$env_python" -m pip install "${packages[@]}"
# The project imports the shipped Apple source directly. Expose it in this
# environment as well, without building an editable wheel in the source tree.
if [[ "$profile" == depth ]]; then
  site_dir=$("$env_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$bundle_dir/Depth Pro 2/code/src" > "$site_dir/bundle-depth-pro-2.pth"
fi
base_torch=$("$base_python" -c 'import pathlib,torch,torchvision; print(pathlib.Path(torch.__file__).resolve(),pathlib.Path(torchvision.__file__).resolve())')
env_torch=$("$env_python" -c 'import pathlib,torch,torchvision; print(pathlib.Path(torch.__file__).resolve(),pathlib.Path(torchvision.__file__).resolve())')
if [[ "$base_torch" != "$env_torch" ]]; then
  echo "The environment is importing a different torch or torchvision than the image." >&2
  exit 1
fi
"$env_python" "$bundle_dir/scripts/check_environment.py" --profile "$profile" --device cuda
"$env_python" -m pip list --local --format=freeze > "$env_dir/installed-local.txt"
printf 'Environment ready: %s\n' "$env_python"
