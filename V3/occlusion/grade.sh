#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
u=runs/v3-occlusion-20261214
arm=$1; shift
mode=full; if [[ " $* " = *" --partial "* ]]; then mode=preview; fi
if [ "$mode" = preview ]; then
  until grep -q "^finished ${arm}_preview " "$u/gpu.log"; do
    if grep -q "^failed ${arm}_preview" "$u/gpu.log"; then exit 3; fi
    sleep 2
  done
else
  until [ -f "$u/$arm-complete.json" ]; do
    if grep -q "^failed ${arm}$" "$u/gpu.log"; then exit 3; fi
    sleep 2
  done
fi
for cmd in score identity verify verdict; do
  python3 -B -m "V3.occlusion.$cmd" "$arm" "$@"
done
